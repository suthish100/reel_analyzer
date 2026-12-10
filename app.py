"""
app.py - ReelVault V2: Full-Video AI Analysis & Knowledge Research Engine

Extends the existing FastAPI + HTML/CSS/JavaScript dashboard with:
- Persistent metadata.json & libraries.json atomic storage (no SQLite migration)
- Full-video AI analysis control center (Start, Pause, Resume, Retry, Re-analyze)
- Provider-independent AI integration & Provider Settings UI
- Automatic quota detection, checkpointing, and crash recovery
"""

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import error_classifier
import notifications
import rag_engine
import storage
from ai_providers import ProviderError, get_provider_instance
from classifier import TAXONOMY, TOPIC_CLUSTERS, classify_reel
from fetch_metadata import evaluate_meaningful_text, parse_saved_posts
from queue_manager import queue_manager

# Ensure existing metadata records have compatible analysis_status defaults on startup
_recovered_count = storage.recover_stale_records()

app = FastAPI(title="ReelVault V2 – Full-Video AI Knowledge Engine", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- REQUEST MODELS ---
class CreateLibraryRequest(BaseModel):
    name: str


class AddToLibraryRequest(BaseModel):
    library_name: str
    reel_url: str


class BatchLibraryRequest(BaseModel):
    library_name: str
    reel_urls: List[str]


class ChatRequest(BaseModel):
    reel_url: str
    message: str
    chat_history: Optional[List[Dict[str, str]]] = None


class SynthesizePlanRequest(BaseModel):
    reel_urls: List[str]
    goal: Optional[str] = None


class RagAskRequest(BaseModel):
    query: str
    category: Optional[str] = None
    top_k: int = 8
    chat_history: Optional[List[Dict[str, str]]] = None


class ReanalyzeRequest(BaseModel):
    url: str


class ReanalyzeAllRequest(BaseModel):
    confirm: bool = False


class ProviderUpsertRequest(BaseModel):
    id: str
    name: str
    type: str = "gemini"  # gemini | openai_compatible
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    supports_video: bool = True
    enabled: bool = True


class ProviderActionRequest(BaseModel):
    id: str


class ProviderToggleRequest(BaseModel):
    id: str
    enabled: bool


# --- PROMPT TEMPLATE WITH THE 8 RESEARCH INSTRUCTIONS ---
RESEARCH_INSTRUCTIONS = """### Research Instructions

1. First, attempt to access and understand the original Reel using its URL.
2. If the Reel is inaccessible, explicitly state that you are working from the supplied caption and metadata only.
3. Do not invent tools, features or workflows that are not supported by the available evidence.
4. Research the relevant official documentation and available open-source implementations.
5. Distinguish between what the Reel actually demonstrates and your own recommended implementation.
6. Provide a practical implementation guide, including code where appropriate.
7. Include estimated costs, API dependencies, limitations and self-hosted alternatives.
8. Recommend the most practical implementation based on reliability, maintainability and cost."""


def format_single_reel_prompt(reel: Dict[str, Any]) -> str:
    tags = ", ".join(reel.get("tags") or [])
    va = reel.get("video_analysis") or {}
    va_summary = ""
    if isinstance(va, dict) and va:
        ov = va.get("video_overview", {})
        tools = va.get("tools_and_technologies", {})
        audio = va.get("audio_analysis", {})
        va_summary = (
            f"\n- **Main Subject:** {ov.get('main_subject', '')}"
            f"\n- **Core Concept:** {ov.get('core_concept', '')}"
            f"\n- **Detailed Video Summary:** {ov.get('detailed_summary', '')}"
            f"\n- **Observed Tools:** {', '.join(tools.get('tool_names') or [])}"
            f"\n- **Spoken Audio Summary:** {audio.get('spoken_explanations', '')}"
        )

    return f"""I saved this Instagram Reel and want to research and implement the workflow it demonstrates.

### Reel Context
- **Reel URL:** {reel.get('url')}
- **Creator:** @{reel.get('uploader') or reel.get('original_creator')}
- **Category:** {reel.get('category')} → {reel.get('subcategory')}
- **Topic / Concept:** {reel.get('topic_cluster') or 'General Workflow'}
- **Takeaway:** {reel.get('takeaway')}
- **Hashtags:** {tags}

### Provided Caption & Notes:
{reel.get('caption') or 'No caption provided.'}

### Full-Video AI Analysis (if completed):
{va_summary or reel.get('multimodal_summary') or 'Full-video analysis not yet performed.'}

---

{RESEARCH_INSTRUCTIONS}
"""


def format_multi_reel_prompt(reels: List[Dict[str, Any]], goal: Optional[str] = None) -> str:
    reels_text = []
    for i, r in enumerate(reels, 1):
        va = r.get("video_analysis") or {}
        ov = va.get("video_overview", {}) if isinstance(va, dict) else {}
        summary = ov.get("detailed_summary") or r.get("multimodal_summary") or (r.get("caption") or "").strip()[:300]
        reels_text.append(f"""#### Reel #{i}:
- **URL:** {r.get('url')}
- **Creator:** @{r.get('uploader')}
- **Category:** {r.get('category')} → {r.get('subcategory')}
- **Key Takeaway:** {r.get('takeaway')}
- **Video / Caption Overview:** {summary}
""")

    goal_str = goal if goal else "Compare the approaches shown in these saved Reels and turn them into a single, cohesive, production-ready implementation plan."

    return f"""I have saved {len(reels)} Instagram Reels on related topics and want to synthesize their concepts.

### Objective
{goal_str}

### Saved Reels Data:
{chr(10).join(reels_text)}

---

{RESEARCH_INSTRUCTIONS}

### Required Output Structure:
1. **Comparative Analysis Matrix:** Compare the tools, architectural approaches, pros, and cons shown across these reels.
2. **Synthesized Architecture:** How the best ideas from these reels combine into a unified solution.
3. **Step-by-Step Implementation Plan:** Clear execution phases with code templates, configuration, and dependencies.
4. **Pitfalls & Production Advice:** Common failure modes, rate limits, and maintainability tips.
"""


# --- EXISTING CATALOG & KNOWLEDGE ROUTES (USING metadata.json & libraries.json) ---

@app.get("/api/taxonomy")
def get_taxonomy():
    return {
        "categories": TAXONOMY,
        "topic_clusters": list(TOPIC_CLUSTERS.keys()),
    }


@app.get("/api/stats")
def get_stats():
    db = storage.load_metadata()
    libs = storage.load_libraries()
    prov_cfg = storage.get_sanitized_providers_config()
    active_pid = prov_cfg.get("active_provider") or "gemini"
    active_prov = prov_cfg.get("providers", {}).get(active_pid, {})

    categories_count: Dict[str, int] = defaultdict(int)
    subcategories_count: Dict[str, int] = defaultdict(int)
    clusters_count: Dict[str, int] = defaultdict(int)

    for item in db.values():
        cat = item.get("category") or "Uncategorized"
        sub = item.get("subcategory") or "General"
        cluster = item.get("topic_cluster")
        categories_count[cat] += 1
        subcategories_count[sub] += 1
        if cluster:
            clusters_count[cluster] += 1

    return {
        "total_reels": len(db),
        "total_libraries": len(libs),
        "categories_count": dict(sorted(categories_count.items(), key=lambda x: x[1], reverse=True)),
        "subcategories_count": dict(sorted(subcategories_count.items(), key=lambda x: x[1], reverse=True)),
        "clusters_count": dict(sorted(clusters_count.items(), key=lambda x: x[1], reverse=True)),
        "has_gemini": active_prov.get("has_api_key", False),
        "gemini_model": active_prov.get("model") or "gemini-3.8-flash",
    }


@app.get("/api/reels")
def list_reels(
    category: Optional[str] = None,
    subcategory: Optional[str] = None,
    topic_cluster: Optional[str] = None,
    library: Optional[str] = None,
    analysis_status: Optional[str] = None,
    error_category: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 500,
    offset: int = 0,
):
    db = storage.load_metadata()
    libs = storage.load_libraries()

    filtered = [storage.ensure_analysis_defaults(r) for r in db.values()]

    if library:
        target_urls = set(libs.get(library, []))
        filtered = [r for r in filtered if r.get("url") in target_urls]

    if category and category != "All":
        filtered = [r for r in filtered if r.get("category") == category]

    if subcategory and subcategory != "All":
        filtered = [r for r in filtered if r.get("subcategory") == subcategory]

    if topic_cluster and topic_cluster != "All":
        filtered = [r for r in filtered if r.get("topic_cluster") == topic_cluster]

    if analysis_status and analysis_status != "All":
        if analysis_status == "unanalyzable":
            filtered = [
                r for r in filtered
                if (r.get("analysis_status") or "pending")
                in (
                    "source_access_failed",
                    "SOURCE_ACCESS_FAILED",
                    "COOKIE_EXPIRED",
                    "RATE_LIMITED",
                    "UNAVAILABLE",
                    "unsupported_video_source",
                    "analysis_failed",
                    "failed",
                )
            ]
        else:
            filtered = [r for r in filtered if (r.get("analysis_status") or "pending") == analysis_status]

    if error_category and error_category != "All":
        filtered = [
            r for r in filtered
            if (error_classifier.classify_reel_error(r) or {}).get("category") == error_category
        ]

    if search:
        q = search.lower().strip()
        filtered = [
            r for r in filtered
            if q in (r.get("caption") or "").lower()
            or q in (r.get("uploader") or "").lower()
            or q in (r.get("takeaway") or "").lower()
            or q in (r.get("multimodal_summary") or "").lower()
            or q in json.dumps(r.get("video_analysis") or {}, ensure_ascii=False).lower()
            or any(q in t.lower() for t in (r.get("tags") or []))
        ]

    filtered.sort(key=lambda x: x.get("saved_date") or "", reverse=True)
    paginated = filtered[offset : offset + limit]

    url_to_libs: Dict[str, List[str]] = defaultdict(list)
    for lname, lurls in libs.items():
        for u in lurls:
            url_to_libs[u].append(lname)

    for r in paginated:
        r["in_libraries"] = url_to_libs.get(r.get("url", ""), [])
        r["error_info"] = error_classifier.classify_reel_error(r)

    return {
        "total_matching": len(filtered),
        "limit": limit,
        "offset": offset,
        "reels": paginated,
    }


@app.get("/api/search/knowledge")
def search_knowledge(q: str, limit: int = 25):
    """
    Knowledge search across captions, takeaways, tags, and full-video AI analysis
    stored in metadata.json.
    """
    if not q or not q.strip():
        return {"query": q, "total": 0, "results": []}

    stop_words = {
        "show", "me", "find", "all", "which", "reels", "reel", "video", "videos",
        "saved", "contain", "related", "to", "how", "do", "i", "the", "a", "an", "teach",
    }
    raw_tokens = [t.lower() for t in re.findall(r"[\w-]+", q) if len(t) > 1]
    tokens = [t for t in raw_tokens if t not in stop_words] or raw_tokens

    db = storage.load_metadata()
    scored = []

    for rec in db.values():
        r = storage.ensure_analysis_defaults(rec)
        haystack_parts = [
            r.get("takeaway") or "",
            r.get("caption") or "",
            r.get("multimodal_summary") or "",
            r.get("uploader") or "",
            r.get("category") or "",
            r.get("subcategory") or "",
            " ".join(r.get("tags") or []),
            json.dumps(r.get("video_analysis") or {}, ensure_ascii=False),
        ]
        haystack = "\n".join(haystack_parts).lower()

        score = 0.0
        matched_tokens = 0
        for tok in tokens:
            cnt = haystack.count(tok)
            if cnt > 0:
                matched_tokens += 1
                score += min(5, cnt)
                if tok in (r.get("takeaway") or "").lower():
                    score += 3.0
                if tok in " ".join(r.get("tags") or []).lower():
                    score += 2.0

        if matched_tokens > 0:
            # Prefer records matching more query terms
            final_score = score + (matched_tokens * 4.0)
            snippet = r.get("caption") or r.get("multimodal_summary") or ""
            if len(snippet) > 220:
                snippet = snippet[:220] + "..."
            for tok in tokens:
                snippet = re.sub(
                    f"({re.escape(tok)})",
                    r'<mark class="bg-amber-500/30 text-amber-200 px-1 rounded">\1</mark>',
                    snippet,
                    flags=re.IGNORECASE,
                )
            item = dict(r)
            item["search_rank"] = round(final_score, 2)
            item["caption_snippet"] = snippet
            scored.append(item)

    scored.sort(key=lambda x: x["search_rank"], reverse=True)
    results = scored[:limit]
    return {"query": q, "total": len(results), "results": results}


# --- CUSTOM LIBRARIES ROUTES ---

@app.get("/api/libraries")
def get_libraries():
    return storage.get_libraries_summary()


@app.post("/api/libraries")
def create_library(payload: CreateLibraryRequest):
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Library name cannot be empty")
    try:
        storage.create_library(name)
        return {"status": "success", "message": f"Library '{name}' created"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/libraries/{lib_name}")
def delete_library(lib_name: str):
    storage.delete_library(lib_name)
    return {"status": "success", "message": f"Library '{lib_name}' deleted"}


@app.post("/api/libraries/toggle")
def toggle_reel_in_library(payload: AddToLibraryRequest):
    action = storage.toggle_reel_in_library(payload.library_name, payload.reel_url)
    return {"status": "success", "action": action, "library": payload.library_name}


@app.post("/api/libraries/batch-add")
def batch_add_to_library(payload: BatchLibraryRequest):
    for u in payload.reel_urls:
        storage.toggle_reel_in_library(payload.library_name, u)
    return {"status": "success", "count": len(payload.reel_urls), "library": payload.library_name}


# --- RESEARCH PROMPT & CHAT ROUTES ---

@app.post("/api/research/prompt")
def get_research_prompt(payload: Dict[str, Any]):
    url = payload.get("url")
    urls = payload.get("urls")
    db = storage.load_metadata()

    if urls and len(urls) > 1:
        reels = [db[u] for u in urls if u in db]
        prompt = format_multi_reel_prompt(reels, goal=payload.get("goal"))
    elif url:
        if url not in db:
            raise HTTPException(status_code=404, detail="Reel not found")
        prompt = format_single_reel_prompt(db[url])
    else:
        raise HTTPException(status_code=400, detail="Must provide 'url' or 'urls'")

    return {"status": "success", "prompt": prompt}


@app.post("/api/research/synthesize-plan")
def synthesize_implementation_plan(payload: SynthesizePlanRequest):
    db = storage.load_metadata()
    reels = [db[u] for u in payload.reel_urls if u in db]
    if not reels:
        raise HTTPException(status_code=400, detail="No reels found for provided URLs")

    prompt = format_multi_reel_prompt(reels, goal=payload.goal)
    ai_synthesis = None
    try:
        provider = get_provider_instance()
        ai_synthesis = provider.generate_text(prompt)
    except Exception as e:
        ai_synthesis = f"[Note: Live AI call unavailable ({e}). Use the prompt below with your preferred model.]"

    return {
        "status": "success",
        "selected_reels_count": len(reels),
        "reels": [{"url": r["url"], "uploader": r.get("uploader"), "takeaway": r.get("takeaway")} for r in reels],
        "generated_prompt": prompt,
        "ai_synthesis": ai_synthesis,
    }


@app.post("/api/chat")
def chat_about_reel(payload: ChatRequest):
    reel = storage.get_reel(payload.reel_url)
    if not reel:
        raise HTTPException(status_code=404, detail="Reel not found in database")

    try:
        provider = get_provider_instance()
        prompt = f"{format_single_reel_prompt(reel)}\n\n### User Question:\n{payload.message}"
        reply = provider.generate_text(prompt)
        return {"status": "success", "reply": reply, "reel_url": payload.reel_url}
    except ProviderError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI Chat error: {str(e)}")


# --- INCREMENTAL INSTAGRAM IMPORT ---

@app.post("/api/upload")
async def upload_saved_posts(file: UploadFile = File(...)):
    """
    Incremental Instagram JSON import:
    - Normalizes URLs
    - Preserves all existing completed analyses, takeaways, and custom libraries
    - Queues only genuinely new Reels with analysis_status='pending'
    """
    if not file.filename or not file.filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="Only JSON files are supported")

    content = await file.read()
    temp_upload = Path("temp_upload.json")
    temp_upload.write_bytes(content)

    try:
        new_entries = parse_saved_posts(temp_upload)
    except Exception as e:
        if temp_upload.exists():
            temp_upload.unlink()
        raise HTTPException(status_code=400, detail=f"Failed to parse JSON: {e}")

    temp_upload.unlink()

    db = storage.load_metadata()
    added_count = 0
    existing_count = 0

    for e in new_entries:
        url = e["url"]
        if url in db:
            existing_count += 1
            continue

        caption = e.get("initial_caption", "")
        creator = e.get("original_creator", "unknown")
        hashtags = e.get("initial_hashtags", [])
        text_eval = evaluate_meaningful_text(caption=caption, min_words=5)

        record = storage.ensure_analysis_defaults({
            "url": url,
            "shortcode": e.get("shortcode") or "reel",
            "uploader": creator,
            "original_creator": creator,
            "saved_date": e.get("saved_date", ""),
            "post_timestamp": e.get("timestamp", 0),
            "caption": caption,
            "description": caption,
            "accessibility_text": "",
            "multimodal_summary": "",
            "tags": hashtags,
            "status": "success",
            "meaningful_word_count": text_eval["meaningful_word_count"],
            "meaningful_sample": text_eval["meaningful_sample"],
            "flagged_multimodal": text_eval["flagged_multimodal"],
            "multimodal_reason": text_eval["multimodal_reason"],
            "analysis_status": "pending",
        })
        classified = classify_reel(record)
        record.update(classified)
        db[url] = record
        added_count += 1

    storage.save_metadata(db)

    if added_count > 0:
        notifications.add_notification(
            "Instagram JSON Imported",
            f"Added {added_count} new Reel(s) to pending queue ({existing_count} existing preserved).",
            level="success",
        )

    return {
        "status": "success",
        "message": f"Added {added_count} new reels to pending queue ({existing_count} existing preserved).",
        "total_reels_now": len(db),
        "newly_added": added_count,
        "already_existing": existing_count,
    }


# --- AI ANALYSIS CONTROL CENTER ROUTES ---

@app.get("/api/analysis/status")
def get_analysis_status():
    return queue_manager.get_status_summary()


@app.get("/api/analysis/error-breakdown")
def get_error_breakdown():
    db = storage.load_metadata()
    return error_classifier.summarize_error_breakdown(db)


# --- PERPLEXITY-STYLE RAG KNOWLEDGE BASE ROUTES ---

@app.get("/api/rag/status")
def get_rag_status():
    return rag_engine.get_rag_status()


@app.post("/api/rag/index")
def sync_rag_index():
    return rag_engine.sync_embeddings()


@app.post("/api/rag/ask")
def ask_rag_knowledge_base(payload: RagAskRequest):
    q = (payload.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    return rag_engine.ask_knowledge_base(
        query=q,
        top_k=max(1, min(15, payload.top_k)),
        category=payload.category,
        chat_history=payload.chat_history,
    )


@app.post("/api/analysis/start")
def start_analysis():
    return queue_manager.start(include_failed=False)


@app.post("/api/analysis/pause")
def pause_analysis():
    return queue_manager.pause()


@app.post("/api/analysis/resume")
def resume_analysis():
    return queue_manager.resume()


@app.post("/api/analysis/retry-failed")
def retry_failed_analysis():
    return queue_manager.retry_failed()


@app.post("/api/analysis/reanalyze")
def reanalyze_single_reel(payload: ReanalyzeRequest):
    return queue_manager.reanalyze_reel(payload.url)


@app.post("/api/analysis/reanalyze-all")
def reanalyze_all_reels(payload: ReanalyzeAllRequest):
    if not payload.confirm:
        raise HTTPException(status_code=400, detail="Confirmation required to re-analyze all Reels.")
    return queue_manager.reanalyze_all()


# --- PROVIDER SETTINGS ROUTES (CREDENTIALS NEVER EXPOSED) ---

@app.get("/api/providers")
def get_providers():
    return storage.get_sanitized_providers_config()


@app.post("/api/providers")
def upsert_provider(payload: ProviderUpsertRequest):
    cfg = storage.load_providers_config()
    pid = payload.id.strip()
    if not pid:
        raise HTTPException(status_code=400, detail="Provider ID is required")

    if payload.api_key and payload.api_key.strip():
        storage.set_provider_api_key(pid, payload.api_key.strip())

    existing = cfg["providers"].get(pid, {})
    cfg["providers"][pid] = {
        "id": pid,
        "name": payload.name.strip() or pid,
        "type": payload.type,
        "model": payload.model.strip(),
        "base_url": payload.base_url.strip() if payload.base_url else None,
        "supports_video": payload.supports_video,
        "enabled": payload.enabled,
        "last_tested_at": existing.get("last_tested_at"),
        "connection_status": existing.get("connection_status", "untested"),
    }
    storage.save_providers_config(cfg)
    return {"status": "success", "providers": storage.get_sanitized_providers_config()}


@app.post("/api/providers/activate")
def activate_provider(payload: ProviderActionRequest):
    cfg = storage.load_providers_config()
    if payload.id not in cfg.get("providers", {}):
        raise HTTPException(status_code=404, detail="Provider not found")
    cfg["active_provider"] = payload.id
    storage.save_providers_config(cfg)
    return {"status": "success", "active_provider": payload.id}


@app.post("/api/providers/toggle")
def toggle_provider(payload: ProviderToggleRequest):
    cfg = storage.load_providers_config()
    if payload.id not in cfg.get("providers", {}):
        raise HTTPException(status_code=404, detail="Provider not found")
    cfg["providers"][payload.id]["enabled"] = payload.enabled
    storage.save_providers_config(cfg)
    return {"status": "success", "id": payload.id, "enabled": payload.enabled}


@app.post("/api/providers/test")
def test_provider(payload: ProviderActionRequest):
    cfg = storage.load_providers_config()
    if payload.id not in cfg.get("providers", {}):
        raise HTTPException(status_code=404, detail="Provider not found")

    try:
        provider = get_provider_instance(payload.id)
        result = provider.test_connection()
        cfg["providers"][payload.id]["connection_status"] = "connected"
        cfg["providers"][payload.id]["last_tested_at"] = datetime.now(timezone.utc).isoformat()
        storage.save_providers_config(cfg)
        return result
    except ProviderError as exc:
        cfg["providers"][payload.id]["connection_status"] = f"error: {exc.kind.value}"
        cfg["providers"][payload.id]["last_tested_at"] = datetime.now(timezone.utc).isoformat()
        storage.save_providers_config(cfg)
        raise HTTPException(status_code=400, detail=str(exc))


# --- SINGLE PAGE APPLICATION (UI) ---
@app.get("/", response_class=HTMLResponse)
def index_page():
    return """
<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ReelVault V2 • Full-Video AI Analysis & Knowledge Engine</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://unpkg.com/lucide@latest"></script>
  <script src="https://unpkg.com/vue@3/dist/vue.global.prod.js"></script>
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          colors: {
            brand: { 50: '#f0f9ff', 500: '#0284c7', 600: '#0369a1', 700: '#075985' },
            surface: { 800: '#1e293b', 900: '#0f172a', 950: '#020617' }
          }
        }
      }
    }
  </script>
  <style>
    [v-cloak] { display: none; }
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #0f172a; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
  </style>
</head>
<body class="bg-surface-950 text-slate-100 min-h-screen flex flex-col font-sans antialiased">
  <div id="app" v-cloak class="flex flex-col min-h-screen">
    
    <!-- TOP NAVBAR -->
    <header class="sticky top-0 z-40 bg-surface-900/95 backdrop-blur border-b border-slate-800 px-6 py-3.5 flex items-center justify-between gap-4">
      <div class="flex items-center gap-3">
        <div class="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-500 via-blue-600 to-indigo-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
          <i data-lucide="brain-circuit" class="w-5 h-5 text-white"></i>
        </div>
        <div>
          <h1 class="text-base font-bold tracking-tight text-white flex items-center gap-2">
            ReelVault
            <span class="text-[10px] font-bold px-2 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">V2 Full-Video AI</span>
          </h1>
          <p class="text-xs text-slate-400">{{ stats.total_reels || 0 }} reels • {{ analysisStatus.completed_reels || 0 }} analyzed</p>
        </div>
      </div>

      <!-- VIEW TOGGLE -->
      <div class="flex items-center bg-surface-800 p-1 rounded-xl border border-slate-700">
        <button 
          @click="activeView = 'catalog'"
          :class="activeView === 'catalog' ? 'bg-brand-600 text-white font-semibold shadow' : 'text-slate-400 hover:text-white'"
          class="px-4 py-1.5 rounded-lg text-xs flex items-center gap-2 transition"
        >
          <i data-lucide="layout-grid" class="w-3.5 h-3.5"></i>
          <span>Catalog Explorer</span>
        </button>
        <button 
          @click="activeView = 'search'"
          :class="activeView === 'search' ? 'bg-purple-600 text-white font-semibold shadow' : 'text-slate-400 hover:text-white'"
          class="px-4 py-1.5 rounded-lg text-xs flex items-center gap-2 transition"
        >
          <i data-lucide="sparkles" class="w-3.5 h-3.5"></i>
          <span>Knowledge & Research</span>
        </button>
      </div>

      <!-- TOP ACTIONS -->
      <div class="flex items-center gap-2.5">
        <button @click="openProviderModal" class="bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold px-3.5 py-2 rounded-xl border border-slate-700 flex items-center gap-2 transition">
          <i data-lucide="settings" class="w-4 h-4 text-amber-400"></i>
          <span>Provider Settings</span>
        </button>
        <label class="cursor-pointer bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold px-3.5 py-2 rounded-xl border border-slate-700 flex items-center gap-2 transition shadow">
          <i data-lucide="upload-cloud" class="w-4 h-4 text-cyan-400"></i>
          <span>Upload JSON</span>
          <input type="file" accept=".json" @change="handleFileUpload" class="hidden" />
        </label>
        <button @click="openNewLibraryModal" class="bg-brand-600 hover:bg-brand-500 text-white text-xs font-semibold px-3.5 py-2 rounded-xl flex items-center gap-2 transition shadow shadow-brand-500/20">
          <i data-lucide="folder-plus" class="w-4 h-4"></i>
          <span>New Library</span>
        </button>
      </div>
    </header>

    <!-- MAIN BODY -->
    <div class="flex-1 flex overflow-hidden">
      
      <!-- SIDEBAR -->
      <aside class="w-72 bg-surface-900 border-r border-slate-800 p-5 flex flex-col gap-6 overflow-y-auto">
        
        <!-- LIBRARIES SECTION -->
        <div>
          <div class="flex items-center justify-between mb-3">
            <h3 class="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-2">
              <i data-lucide="bookmark" class="w-3.5 h-3.5 text-pink-400"></i>
              Custom Libraries
            </h3>
            <span class="text-xs text-slate-500">{{ libraries.length }}</span>
          </div>

          <div class="space-y-1">
            <button 
              @click="selectLibrary(null)"
              :class="activeLibrary === null ? 'bg-brand-500/15 text-brand-300 font-semibold border-brand-500/30' : 'text-slate-300 hover:bg-slate-800/60 border-transparent'"
              class="w-full text-left px-3 py-2 rounded-lg text-xs flex items-center justify-between border transition"
            >
              <span class="flex items-center gap-2"><i data-lucide="layers" class="w-3.5 h-3.5"></i> All Saved Reels</span>
              <span class="text-[11px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">{{ stats.total_reels || 0 }}</span>
            </button>

            <div v-for="lib in libraries" :key="lib.name" class="group flex items-center justify-between">
              <button 
                @click="selectLibrary(lib.name)"
                :class="activeLibrary === lib.name ? 'bg-brand-500/20 text-brand-300 font-semibold border-brand-500/30' : 'text-slate-300 hover:bg-slate-800/60 border-transparent'"
                class="flex-1 text-left px-3 py-2 rounded-lg text-xs flex items-center justify-between border transition truncate"
              >
                <span class="flex items-center gap-2 truncate">
                  <i data-lucide="folder" class="w-3.5 h-3.5 text-amber-400 shrink-0"></i>
                  <span class="truncate">{{ lib.name }}</span>
                </span>
                <span class="text-[11px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 shrink-0">{{ lib.count }}</span>
              </button>
              <button @click.stop="deleteLibrary(lib.name)" class="opacity-0 group-hover:opacity-100 p-1.5 text-slate-400 hover:text-red-400 transition" title="Delete Library">
                <i data-lucide="trash-2" class="w-3.5 h-3.5"></i>
              </button>
            </div>
          </div>
        </div>

        <!-- TOPIC CLUSTERS -->
        <div>
          <h3 class="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-2 mb-2">
            <i data-lucide="git-merge" class="w-3.5 h-3.5 text-purple-400"></i>
            Content Clusters
          </h3>
          <p class="text-[11px] text-slate-500 mb-2.5">Reels covering identical tools & concepts across multiple creators</p>

          <div class="space-y-1">
            <button 
              @click="selectCluster(null)"
              :class="activeCluster === null ? 'bg-purple-500/15 text-purple-300 font-semibold' : 'text-slate-300 hover:bg-slate-800/60'"
              class="w-full text-left px-3 py-1.5 rounded-lg text-xs flex items-center justify-between transition"
            >
              <span>All Topics</span>
            </button>
            <button 
              v-for="(count, cluster) in stats.clusters_count" 
              :key="cluster"
              @click="selectCluster(cluster)"
              :class="activeCluster === cluster ? 'bg-purple-500/20 text-purple-300 font-semibold border border-purple-500/30' : 'text-slate-300 hover:bg-slate-800/60 border border-transparent'"
              class="w-full text-left px-3 py-1.5 rounded-lg text-xs flex items-center justify-between transition"
            >
              <span class="truncate pr-2">{{ cluster }}</span>
              <span class="text-[11px] px-1.5 py-0.5 rounded bg-slate-800 text-purple-400 font-mono">{{ count }}</span>
            </button>
          </div>
        </div>

      </aside>

      <!-- MAIN CONTENT -->
      <main class="flex-1 flex flex-col overflow-y-auto p-6 gap-5 relative">

        <!-- ==================== AI ANALYSIS CONTROL CENTER ==================== -->
        <section class="bg-surface-900 border border-slate-800 rounded-2xl p-4 shadow-lg space-y-3">
          <div class="flex flex-wrap items-center justify-between gap-3">
            <div class="flex items-center gap-3">
              <div class="w-8 h-8 rounded-lg bg-cyan-500/15 border border-cyan-500/30 flex items-center justify-center text-cyan-300">
                <i data-lucide="film" class="w-4 h-4"></i>
              </div>
              <div>
                <h2 class="text-sm font-bold text-white flex items-center gap-2">
                  AI Video Analysis Control Center
                  <span 
                    :class="{
                      'bg-emerald-500/20 text-emerald-300 border-emerald-500/30': analysisStatus.processing_status === 'running' || analysisStatus.processing_status === 'completed',
                      'bg-amber-500/20 text-amber-300 border-amber-500/30': analysisStatus.processing_status === 'paused',
                      'bg-slate-800 text-slate-300 border-slate-700': analysisStatus.processing_status === 'idle'
                    }"
                    class="text-[10px] uppercase font-bold px-2 py-0.5 rounded-full border"
                  >
                    {{ analysisStatus.processing_status || 'idle' }}
                  </span>
                </h2>
                <p class="text-[11px] text-slate-400">
                  Provider: <strong class="text-slate-200">{{ analysisStatus.current_provider }}</strong> • 
                  Model: <strong class="text-cyan-300">{{ analysisStatus.current_model }}</strong>
                  <span v-if="analysisStatus.currently_processing_reel"> • Processing: <span class="text-amber-300 font-mono">{{ analysisStatus.currently_processing_reel }}</span></span>
                </p>
              </div>
            </div>

            <!-- CONTROL BUTTONS -->
            <div class="flex flex-wrap items-center gap-2">
              <button 
                v-if="analysisStatus.processing_status !== 'running' && analysisStatus.processing_status !== 'paused'"
                @click="controlAnalysis('start')"
                class="bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition"
              >
                <i data-lucide="play" class="w-3.5 h-3.5"></i>
                <span>Start Analysis</span>
              </button>

              <button 
                v-if="analysisStatus.processing_status === 'running'"
                @click="controlAnalysis('pause')"
                class="bg-amber-600 hover:bg-amber-500 text-white text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition"
              >
                <i data-lucide="pause" class="w-3.5 h-3.5"></i>
                <span>Pause Analysis</span>
              </button>

              <button 
                v-if="analysisStatus.processing_status === 'paused'"
                @click="controlAnalysis('resume')"
                class="bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition"
              >
                <i data-lucide="play-circle" class="w-3.5 h-3.5"></i>
                <span>Resume Analysis</span>
              </button>

              <button 
                v-if="analysisStatus.retryable_failed_reels > 0"
                @click="controlAnalysis('retry-failed')"
                class="bg-rose-600/80 hover:bg-rose-500 text-white text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition"
                title="Retry Reels that failed due to API limits, model errors, or transient issues (skips permanently inaccessible Instagram Reels)"
              >
                <i data-lucide="rotate-ccw" class="w-3.5 h-3.5"></i>
                <span>Retry Failed ({{ analysisStatus.retryable_failed_reels }})</span>
              </button>

              <button 
                @click="reanalyzeAll"
                class="bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-semibold px-3 py-1.5 rounded-lg border border-slate-700 flex items-center gap-1.5 transition"
              >
                <i data-lucide="refresh-cw" class="w-3.5 h-3.5"></i>
                <span>Re-analyze All</span>
              </button>
            </div>
          </div>

          <!-- PROGRESS BAR & METRICS -->
          <div class="grid grid-cols-2 sm:grid-cols-5 gap-2.5 text-xs">
            <div class="bg-surface-800/70 rounded-xl px-3 py-2 border border-slate-800">
              <div class="text-[10px] text-slate-400 uppercase">Total Reels</div>
              <div class="text-sm font-bold text-white">{{ analysisStatus.total_reels || 0 }}</div>
            </div>
            <div class="bg-surface-800/70 rounded-xl px-3 py-2 border border-slate-800">
              <div class="text-[10px] text-emerald-400 uppercase">Analyzed</div>
              <div class="text-sm font-bold text-emerald-300">{{ analysisStatus.completed_reels || 0 }}</div>
            </div>
            <div class="bg-surface-800/70 rounded-xl px-3 py-2 border border-slate-800">
              <div class="text-[10px] text-amber-400 uppercase">Pending</div>
              <div class="text-sm font-bold text-amber-300">{{ analysisStatus.pending_reels || 0 }}</div>
            </div>
            <button 
              @click="filterUnanalyzable"
              class="bg-surface-800/70 hover:bg-rose-950/60 rounded-xl px-3 py-2 border border-slate-800 hover:border-rose-500/50 text-left transition cursor-pointer"
              title="Click to view all Reels that cannot be analyzed"
            >
              <div class="text-[10px] text-rose-400 uppercase flex items-center justify-between">
                <span>Cannot Analyze</span>
                <span class="text-[9px] underline">View</span>
              </div>
              <div class="text-sm font-bold text-rose-300">{{ analysisStatus.failed_reels || 0 }}</div>
            </button>
            <div class="bg-surface-800/70 rounded-xl px-3 py-2 border border-slate-800">
              <div class="text-[10px] text-cyan-400 uppercase">Progress</div>
              <div class="text-sm font-bold text-cyan-300">{{ analysisStatus.progress_percentage || 0 }}%</div>
            </div>
          </div>

          <div class="w-full h-2 bg-surface-800 rounded-full overflow-hidden">
            <div 
              class="h-full bg-gradient-to-r from-cyan-500 to-emerald-500 transition-all duration-500"
              :style="{ width: (analysisStatus.progress_percentage || 0) + '%' }"
            ></div>
          </div>

          <!-- PAUSE / QUOTA / ERROR BANNER -->
          <div v-if="analysisStatus.pause_reason" class="bg-amber-950/60 border border-amber-500/40 rounded-xl p-3 text-xs text-amber-200 whitespace-pre-line flex items-start gap-2.5">
            <i data-lucide="alert-triangle" class="w-4 h-4 text-amber-400 shrink-0 mt-0.5"></i>
            <div class="flex-1">{{ analysisStatus.pause_reason }}</div>
            <button @click="openProviderModal" class="bg-amber-600 hover:bg-amber-500 text-white px-2.5 py-1 rounded-lg text-[11px] font-semibold shrink-0">Configure Provider</button>
          </div>
          <div v-else-if="analysisStatus.most_recent_error" class="text-[11px] text-rose-300 bg-rose-950/40 border border-rose-800/50 rounded-lg px-3 py-1.5">
            <strong>Most recent error:</strong> {{ analysisStatus.most_recent_error }}
          </div>

          <!-- ERROR CATEGORIZATION BREAKDOWN -->
          <div v-if="analysisStatus.error_breakdown && analysisStatus.error_breakdown.total_failed > 0" class="bg-surface-800/50 border border-rose-900/40 rounded-xl p-3 space-y-2">
            <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div class="flex items-center gap-2">
                <i data-lucide="bar-chart-2" class="w-3.5 h-3.5 text-rose-400"></i>
                <span class="font-semibold text-rose-200">Failure Breakdown ({{ analysisStatus.error_breakdown.total_failed }} failed)</span>
                <span class="text-[10px] px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
                  {{ analysisStatus.error_breakdown.retryable_count }} Retryable
                </span>
                <span class="text-[10px] px-2 py-0.5 rounded bg-rose-500/15 text-rose-300 border border-rose-500/30">
                  {{ analysisStatus.error_breakdown.non_retryable_count }} Restricted / Permanent
                </span>
              </div>
              <button @click="showErrorBreakdown = !showErrorBreakdown" class="text-[11px] text-slate-400 hover:text-white underline">
                {{ showErrorBreakdown ? 'Hide Details' : 'Show Categories' }}
              </button>
            </div>
            <div v-if="showErrorBreakdown" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 pt-1">
              <button
                v-for="cat in analysisStatus.error_breakdown.categories"
                :key="cat.category"
                @click="filterByErrorCategory(cat.category)"
                class="text-left p-2.5 rounded-xl border transition bg-surface-900/80 hover:bg-surface-900 flex flex-col gap-1"
                :class="activeErrorCategory === cat.category ? 'border-rose-400 ring-1 ring-rose-400/50' : 'border-slate-800 hover:border-rose-700/60'"
                :title="cat.description"
              >
                <div class="flex items-center justify-between gap-2">
                  <span class="text-[11px] font-semibold text-white truncate">{{ cat.label }}</span>
                  <span class="text-xs font-bold text-rose-300 shrink-0">{{ cat.count }} ({{ cat.percentage }}%)</span>
                </div>
                <div class="text-[10px] text-slate-400 line-clamp-1">{{ cat.description }}</div>
                <div class="flex items-center justify-between text-[10px] pt-0.5">
                  <span :class="cat.retryable ? 'text-amber-300' : 'text-rose-400'">
                    {{ cat.retryable ? '↻ Retryable' : '✕ Login/Audience Restricted' }}
                  </span>
                  <span class="text-cyan-400 underline">Filter →</span>
                </div>
              </button>
            </div>
          </div>
        </section>

        <!-- ==================== VIEW 1: PERPLEXITY-STYLE RAG KNOWLEDGE ENGINE ==================== -->
        <div v-if="activeView === 'search'" class="space-y-6">
          <div class="bg-gradient-to-r from-purple-950/60 via-surface-900 to-indigo-950/60 border border-purple-800/40 rounded-2xl p-6 shadow-xl">
            <div class="flex flex-wrap items-center justify-between gap-3 mb-2">
              <div class="flex items-center gap-2 text-purple-300 text-xs font-bold uppercase tracking-wider">
                <i data-lucide="sparkles" class="w-4 h-4"></i>
                ReelVault RAG • Perplexity-Style Knowledge Engine
              </div>
              <div class="flex flex-wrap items-center gap-2 text-[11px]">
                <span class="px-2.5 py-1 rounded-lg bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-medium">
                  {{ ragStatus.analyzed_reels || 0 }} Analyzed Reels Indexed
                </span>
                <span class="px-2.5 py-1 rounded-lg bg-purple-500/15 text-purple-200 border border-purple-500/30">
                  {{ ragStatus.vector_ready ? ('Hybrid Vector (' + ragStatus.embedded_reels + ') + BM25') : 'BM25 Lexical RAG' }}
                </span>
                <span v-if="ragStatus.knowledge_base_file" class="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300 border border-slate-700 font-mono text-[10px]">
                  KB: {{ ragStatus.knowledge_base_file }}
                </span>
                <span v-if="ragStatus.research_model" class="px-2.5 py-1 rounded-lg bg-indigo-500/15 text-indigo-200 border border-indigo-500/30 font-mono text-[10px]">
                  Model: {{ ragStatus.research_model }}
                </span>
                <button
                  @click="syncRagEmbeddings"
                  :disabled="ragSyncing"
                  class="px-2.5 py-1 rounded-lg bg-surface-800 hover:bg-surface-700 text-cyan-300 border border-slate-700 transition disabled:opacity-50"
                  title="Compute Gemini vector embeddings for all analyzed reels for semantic search"
                >
                  {{ ragSyncing ? 'Syncing...' : 'Sync Vector Index' }}
                </button>
              </div>
            </div>

            <h2 class="text-xl font-bold text-white mb-1.5">Ask Anything Across Your Analyzed Reels</h2>
            <p class="text-xs text-slate-300 mb-4 max-w-3xl leading-relaxed">
              Researches your entire analyzed knowledge base (video overviews, spoken transcripts, tools, steps, and takeaways), synthesizes a grounded report with inline <span class="text-purple-300 font-mono">[1]</span> citations, and lets you navigate directly to every source Reel.
            </p>

            <div class="flex flex-col sm:flex-row gap-2.5">
              <div class="relative flex-1">
                <i data-lucide="search" class="w-5 h-5 text-purple-400 absolute left-4 top-3.5"></i>
                <input 
                  v-model="knowledgeQuery"
                  @keyup.enter="runKnowledgeSearch()"
                  type="text" 
                  placeholder="Ask e.g. 'How do I build AI agents and which GitHub repos were recommended?'"
                  class="w-full bg-surface-900 border border-purple-700/60 rounded-xl pl-12 pr-4 py-3 text-sm text-white placeholder-slate-400 focus:outline-none focus:border-purple-400 focus:ring-1 focus:ring-purple-400 shadow-inner"
                />
              </div>
              <select v-model="ragCategoryScope" class="bg-surface-900 border border-purple-700/50 rounded-xl px-3 py-2.5 text-xs text-slate-200 focus:outline-none focus:border-purple-400">
                <option value="All">All Categories</option>
                <option v-for="(count, cat) in stats.categories_count" :key="cat" :value="cat">{{ cat }}</option>
              </select>
              <button 
                @click="runKnowledgeSearch()" 
                :disabled="knowledgeLoading"
                class="bg-purple-600 hover:bg-purple-500 text-white text-xs font-semibold px-5 py-3 rounded-xl transition shadow flex items-center justify-center gap-2 disabled:opacity-50"
              >
                <i data-lucide="sparkles" class="w-4 h-4"></i>
                <span>{{ knowledgeLoading ? 'Researching...' : 'Ask AI' }}</span>
              </button>
            </div>

            <div class="flex flex-wrap items-center gap-2 mt-4 pt-3 border-t border-purple-900/50">
              <span class="text-[11px] text-purple-300 font-semibold">Try asking:</span>
              <button 
                v-for="q in suggestedQueries" 
                :key="q"
                @click="setAndRunQuery(q)"
                class="text-[11px] bg-purple-900/30 hover:bg-purple-800/50 text-purple-200 border border-purple-700/40 px-2.5 py-1 rounded-lg transition"
              >
                {{ q }}
              </button>
              <button v-if="ragThread.length > 0" @click="clearRagThread" class="ml-auto text-[11px] text-slate-400 hover:text-white underline">
                New Research Thread
              </button>
            </div>
          </div>

          <div v-if="knowledgeLoading" class="py-14 flex flex-col items-center justify-center gap-3 text-slate-400">
            <div class="animate-spin rounded-full h-8 w-8 border-b-2 border-purple-400"></div>
            <p class="text-xs">Searching {{ ragStatus.analyzed_reels || 0 }} analyzed reels & synthesizing cited report...</p>
          </div>

          <!-- PERPLEXITY-STYLE RESEARCH THREAD -->
          <div v-if="ragThread.length > 0" class="space-y-6">
            <div v-for="(turn, tIdx) in ragThread" :key="tIdx" class="bg-surface-900 border border-slate-800 rounded-2xl p-5 sm:p-6 space-y-5 shadow-lg">
              <div class="flex items-start justify-between gap-3 border-b border-slate-800 pb-3">
                <div>
                  <div class="text-[10px] uppercase tracking-wider text-purple-400 font-bold mb-1">Research Query #{{ tIdx + 1 }}</div>
                  <h3 class="text-lg font-bold text-white">{{ turn.query }}</h3>
                </div>
                <div class="text-right text-[11px] text-slate-400 shrink-0">
                  <div>{{ turn.sources.length }} source(s) of {{ turn.total_indexed_reels }}</div>
                  <div class="font-mono text-[10px] text-slate-500">{{ turn.model_used || turn.retrieval_mode }}</div>
                </div>
              </div>

              <!-- CITED SOURCES STRIP (CLICKABLE TO NAVIGATE) -->
              <div v-if="turn.sources.length > 0" class="space-y-2">
                <div class="flex items-center justify-between text-xs">
                  <span class="font-semibold text-slate-300 flex items-center gap-1.5">
                    <i data-lucide="book-open" class="w-3.5 h-3.5 text-cyan-400"></i>
                    Fetched Sources (Click [n] or card to inspect full report)
                  </span>
                  <button @click="selectRagSources(turn.sources)" class="text-[11px] text-purple-400 hover:underline">
                    Select Sources for Plan Synthesis
                  </button>
                </div>
                <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
                  <div
                    v-for="src in turn.sources"
                    :key="src.url"
                    class="bg-surface-800/70 hover:bg-surface-800 border border-slate-700/70 hover:border-purple-500/60 rounded-xl p-3 flex flex-col justify-between gap-2 transition"
                  >
                    <div class="space-y-1">
                      <div class="flex items-center justify-between gap-1.5">
                        <span class="text-[10px] font-bold px-1.5 py-0.5 rounded bg-purple-600/30 text-purple-200 border border-purple-500/40">[{{ src.citation_index }}]</span>
                        <span class="text-[11px] font-semibold text-brand-400 truncate">@{{ src.uploader }}</span>
                      </div>
                      <div class="text-[11px] text-white font-medium line-clamp-2">{{ src.takeaway || src.snippet }}</div>
                      <div class="text-[10px] text-slate-400 truncate">{{ src.category }}</div>
                    </div>
                    <div class="flex items-center justify-between gap-1 pt-1.5 border-t border-slate-700/50 text-[10px]">
                      <button @click="openAnalysisModal(src)" class="text-emerald-300 hover:text-emerald-200 font-semibold">
                        Full Report
                      </button>
                      <button @click="navigateToReelInCatalog(src)" class="text-cyan-300 hover:text-cyan-200">
                        In Catalog
                      </button>
                      <a :href="src.url" target="_blank" class="text-pink-400 hover:text-pink-300">
                        Reel ↗
                      </a>
                    </div>
                  </div>
                </div>
              </div>

              <!-- SYNTHESIZED ANSWER WITH CLICKABLE CITATIONS -->
              <div
                @click="handleCitationClick($event, turn.sources)"
                class="rag-answer text-sm text-slate-200 leading-relaxed space-y-2.5 bg-surface-950/60 border border-slate-800/80 rounded-xl p-4 sm:p-5"
                v-html="renderRagAnswer(turn.answer)"
              ></div>
            </div>

            <!-- FOLLOW-UP QUESTION BAR -->
            <div class="flex gap-2 bg-surface-900 border border-slate-800 rounded-xl p-3">
              <input
                v-model="followUpQuery"
                @keyup.enter="askFollowUp"
                type="text"
                placeholder="Ask a follow-up question in this research thread..."
                class="flex-1 bg-surface-800 border border-slate-700 rounded-lg px-3.5 py-2 text-xs text-white placeholder-slate-400 focus:outline-none focus:border-purple-400"
              />
              <button
                @click="askFollowUp"
                :disabled="knowledgeLoading"
                class="bg-purple-600 hover:bg-purple-500 text-white text-xs font-semibold px-4 py-2 rounded-lg transition disabled:opacity-50"
              >
                Follow Up
              </button>
            </div>
          </div>
        </div>

        <!-- ==================== VIEW 2: CATALOG EXPLORER ==================== -->
        <div v-else class="space-y-5">
          
          <!-- SEARCH + CATEGORY PILLS BAR -->
          <div class="space-y-3">
            <div class="flex flex-wrap items-center gap-2">
              <div class="relative flex-1 min-w-[240px]">
                <i data-lucide="search" class="w-4 h-4 text-slate-400 absolute left-3.5 top-2.5"></i>
                <input 
                  v-model="catalogSearch"
                  @input="debounceCatalogSearch"
                  @keyup.enter="askCatalogOverview"
                  type="text"
                  placeholder="Ask or search e.g. 'which tool used for ai video editing' (Press Enter for AI Answer)..."
                  class="w-full bg-surface-900 border border-slate-800 rounded-xl pl-10 pr-24 py-2 text-xs text-slate-200 placeholder-slate-400 focus:outline-none focus:border-brand-500"
                />
                <button
                  v-if="catalogSearch.trim()"
                  @click="askCatalogOverview"
                  :disabled="catalogOverviewLoading"
                  class="absolute right-1.5 top-1 bg-purple-600 hover:bg-purple-500 text-white text-[11px] font-semibold px-2.5 py-1 rounded-lg transition disabled:opacity-50"
                  title="Get Google-style AI Answer from Knowledge Base"
                >
                  {{ catalogOverviewLoading ? 'Thinking...' : 'Ask AI' }}
                </button>
              </div>
              <select v-model="activeAnalysisFilter" @change="onAnalysisStatusChange" class="bg-surface-900 border border-slate-800 rounded-xl px-3 py-2 text-xs text-slate-300">
                <option value="All">All Analysis Statuses</option>
                <option value="completed">Completed</option>
                <option value="pending">Pending</option>
                <option value="unanalyzable">Cannot Be Analyzed (All Failed)</option>
                <option value="streaming">Streaming</option>
                <option value="analyzing">Analyzing</option>
                <option value="source_access_failed">Source Access Failed</option>
                <option value="unsupported_video_source">Unsupported Video Source</option>
                <option value="analysis_failed">Analysis Failed</option>
                <option value="retry_required">Retry Required</option>
                <option value="failed">Failed (Legacy)</option>
              </select>
            </div>

            <div class="flex items-center gap-2 overflow-x-auto pb-1 scrollbar-none">
              <button 
                @click="selectCategory('All')"
                :class="activeCategory === 'All' ? 'bg-brand-600 text-white shadow-lg shadow-brand-500/25 font-semibold' : 'bg-surface-900 hover:bg-slate-800 text-slate-300 border border-slate-800'"
                class="px-4 py-2 rounded-xl text-xs whitespace-nowrap transition flex items-center gap-2"
              >
                <span>All Categories</span>
                <span class="px-1.5 py-0.2 rounded-md bg-black/30 text-[11px]">{{ stats.total_reels || 0 }}</span>
              </button>

              <button 
                v-for="(count, cat) in stats.categories_count" 
                :key="cat"
                @click="selectCategory(cat)"
                :class="activeCategory === cat ? 'bg-brand-600 text-white shadow-lg shadow-brand-500/25 font-semibold' : 'bg-surface-900 hover:bg-slate-800 text-slate-300 border border-slate-800'"
                class="px-4 py-2 rounded-xl text-xs whitespace-nowrap transition flex items-center gap-2"
              >
                <span>{{ cat }}</span>
                <span class="px-1.5 py-0.2 rounded-md bg-black/30 text-[11px]">{{ count }}</span>
              </button>
            </div>

            <!-- SUBCATEGORY PILLS -->
            <div v-if="subcategoriesForActiveCat.length > 0" class="flex items-center gap-2 overflow-x-auto pt-1">
              <span class="text-xs font-semibold text-slate-400 uppercase tracking-wider pl-1">Subcategory:</span>
              <button 
                @click="selectSubcategory('All')"
                :class="activeSubcategory === 'All' ? 'bg-slate-700 text-white font-medium' : 'bg-surface-900 text-slate-400 hover:text-white border border-slate-800'"
                class="px-3 py-1 rounded-lg text-xs transition"
              >
                All
              </button>
              <button 
                v-for="sub in subcategoriesForActiveCat" 
                :key="sub"
                @click="selectSubcategory(sub)"
                :class="activeSubcategory === sub ? 'bg-slate-700 text-white font-medium border border-slate-600' : 'bg-surface-900 text-slate-400 hover:text-white border border-slate-800'"
                class="px-3 py-1 rounded-lg text-xs transition flex items-center gap-1.5"
              >
                <span>{{ sub }}</span>
                <span class="text-[10px] text-slate-400">({{ stats.subcategories_count[sub] || 0 }})</span>
              </button>
            </div>

            <!-- ACTIVE FILTERS & COUNT BAR -->
            <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400 bg-surface-900/70 border border-slate-800/80 px-3.5 py-2 rounded-xl">
              <div class="flex flex-wrap items-center gap-1.5">
                <span class="text-slate-300 font-semibold">Showing {{ reels.length }} reel(s)</span>
                <span v-if="activeLibrary" class="px-2 py-0.5 rounded bg-brand-500/20 text-brand-300 border border-brand-500/30">Library: {{ activeLibrary }}</span>
                <span v-if="activeCategory !== 'All'" class="px-2 py-0.5 rounded bg-slate-800 text-slate-200">Category: {{ activeCategory }}</span>
                <span v-if="activeSubcategory !== 'All'" class="px-2 py-0.5 rounded bg-slate-800 text-slate-200">Sub: {{ activeSubcategory }}</span>
                <span v-if="activeCluster" class="px-2 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/30">Cluster: {{ activeCluster }}</span>
                <span v-if="activeAnalysisFilter !== 'All'" class="px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">Status: {{ activeAnalysisFilter }}</span>
                <span v-if="activeErrorCategory !== 'All'" class="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30">Error: {{ activeErrorCategory }}</span>
                <span v-if="catalogSearch.trim()" class="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30">Search: "{{ catalogSearch }}"</span>
              </div>
              <button 
                v-if="activeCategory !== 'All' || activeSubcategory !== 'All' || activeCluster || activeLibrary || activeAnalysisFilter !== 'All' || activeErrorCategory !== 'All' || catalogSearch.trim()"
                @click="resetCatalogFilters" 
                class="text-xs font-semibold text-cyan-400 hover:underline"
              >
                Reset All Filters
              </button>
            </div>
          </div>

          <!-- GOOGLE-STYLE AI OVERVIEW IN TOP SEARCH BAR -->
          <div v-if="catalogOverviewLoading" class="bg-purple-950/30 border border-purple-700/40 rounded-2xl p-4 flex items-center gap-3 text-xs text-purple-200">
            <div class="animate-spin rounded-full h-4 w-4 border-b-2 border-purple-400"></div>
            <span>Researching your Knowledge Base for "{{ catalogSearch }}"...</span>
          </div>
          <div v-else-if="catalogOverview" class="bg-gradient-to-r from-purple-950/50 via-surface-900 to-indigo-950/50 border border-purple-600/40 rounded-2xl p-5 space-y-3 shadow-lg">
            <div class="flex items-center justify-between gap-2">
              <div class="flex items-center gap-2 text-xs font-bold text-purple-300 uppercase tracking-wider">
                <i data-lucide="sparkles" class="w-4 h-4"></i>
                AI Knowledge Overview • {{ catalogOverview.sources.length }} Source(s)
              </div>
              <div class="flex items-center gap-3 text-[11px]">
                <span class="font-mono text-slate-400">{{ catalogOverview.model_used || catalogOverview.retrieval_mode }}</span>
                <button @click="catalogOverview = null" class="text-slate-400 hover:text-white">✕</button>
              </div>
            </div>
            <div
              @click="handleCitationClick($event, catalogOverview.sources)"
              class="text-sm text-slate-200 leading-relaxed space-y-2"
              v-html="renderRagAnswer(catalogOverview.answer)"
            ></div>
            <div v-if="catalogOverview.sources.length > 0" class="flex flex-wrap gap-2 pt-2 border-t border-purple-800/40">
              <button
                v-for="src in catalogOverview.sources"
                :key="src.url"
                @click="openAnalysisModal(src)"
                class="text-[11px] px-2.5 py-1 rounded-lg bg-surface-800 hover:bg-surface-700 border border-slate-700 text-slate-200 flex items-center gap-1.5 transition"
              >
                <span class="font-mono font-bold text-purple-300">[{{ src.citation_index }}]</span>
                <span>@{{ src.uploader }}</span>
              </button>
            </div>
          </div>

          <!-- CATALOG REELS GRID -->
          <div v-if="loading" class="flex flex-col items-center justify-center py-24 gap-3 text-slate-400">
            <div class="animate-spin rounded-full h-8 w-8 border-b-2 border-brand-500"></div>
            <p class="text-sm">Loading reels from knowledge base...</p>
          </div>

          <div v-else-if="reels.length === 0" class="bg-surface-900 border border-slate-800 rounded-2xl p-10 text-center space-y-3">
            <div class="text-sm font-semibold text-white">No reels match the current filters</div>
            <p class="text-xs text-slate-400">Try clearing conflicting category, cluster, or status filters.</p>
            <button @click="resetCatalogFilters" class="px-4 py-2 rounded-xl bg-brand-600 hover:bg-brand-500 text-white text-xs font-semibold transition">
              Reset All Filters
            </button>
          </div>

          <div v-else class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            <div 
              v-for="reel in reels" 
              :key="reel.url"
              @click="handleReelCardClick(reel)"
              class="bg-surface-900 border border-slate-800 rounded-2xl p-4.5 flex flex-col justify-between hover:border-slate-700 transition shadow-sm hover:shadow-md relative cursor-pointer"
            >
              <div>
                <div class="flex items-center justify-between gap-2 mb-2">
                  <div class="flex items-center gap-2 truncate">
                    <input 
                      type="checkbox" 
                      :checked="selectedUrls.includes(reel.url)" 
                      @click.stop
                      @change="toggleSelectReel(reel.url)"
                      class="w-3.5 h-3.5 rounded border-slate-700 bg-surface-800 text-brand-600 cursor-pointer"
                    />
                    <a :href="'https://instagram.com/' + (reel.uploader || 'instagram')" target="_blank" @click.stop class="text-xs font-semibold text-brand-400 hover:underline truncate">
                      @{{ reel.uploader || reel.original_creator || 'unknown' }}
                    </a>
                  </div>
                  <span 
                    :class="{
                      'bg-emerald-500/15 text-emerald-300 border-emerald-500/30': reel.analysis_status === 'completed',
                      'bg-amber-500/15 text-amber-300 border-amber-500/30': reel.analysis_status === 'pending' || reel.analysis_status === 'retry_required',
                      'bg-cyan-500/15 text-cyan-300 border-cyan-500/30': ['streaming','downloading','downloaded','analyzing'].includes(reel.analysis_status),
                      'bg-rose-500/15 text-rose-300 border-rose-500/30': ['failed','source_access_failed','SOURCE_ACCESS_FAILED','COOKIE_EXPIRED','RATE_LIMITED','UNAVAILABLE','unsupported_video_source','analysis_failed'].includes(reel.analysis_status)
                    }"
                    class="text-[10px] font-semibold px-2 py-0.5 rounded-full border uppercase"
                  >
                    {{ reel.analysis_status || 'pending' }}
                  </span>
                </div>

                <!-- FAILURE REASON (VISIBLE ON CARD WHEN FAILED) -->
                <div v-if="['failed','source_access_failed','SOURCE_ACCESS_FAILED','COOKIE_EXPIRED','RATE_LIMITED','UNAVAILABLE','unsupported_video_source','analysis_failed','retry_required'].includes(reel.analysis_status)" class="mb-2.5 px-2.5 py-2 rounded-lg bg-rose-950/60 border border-rose-700/60 text-[11px] text-rose-200 space-y-1">
                  <div class="flex items-center justify-between gap-2">
                    <span class="font-bold text-[10px] uppercase tracking-wider text-rose-300">
                      {{ reel.error_info ? reel.error_info.label : 'Cannot Be Analyzed' }}
                    </span>
                    <span v-if="reel.error_info" class="text-[9px] px-1.5 py-0.5 rounded font-semibold" :class="reel.error_info.retryable ? 'bg-amber-500/20 text-amber-300' : 'bg-rose-500/20 text-rose-300'">
                      {{ reel.error_info.retryable ? 'Retryable' : 'Restricted' }}
                    </span>
                  </div>
                  <div v-if="reel.analysis_error" class="line-clamp-2" :title="reel.analysis_error"><strong>Reason:</strong> {{ reel.analysis_error }}</div>
                </div>

                <div class="flex flex-wrap items-center gap-1.5 mb-2.5">
                  <span class="text-[11px] font-medium px-2 py-0.5 rounded-md bg-slate-800 text-slate-300 border border-slate-700/60">
                    {{ reel.category }}
                  </span>
                  <span class="text-[11px] font-medium px-2 py-0.5 rounded-md bg-brand-500/10 text-brand-300 border border-brand-500/20">
                    {{ reel.subcategory }}
                  </span>
                  <span v-if="reel.topic_cluster" class="text-[10px] font-medium px-1.5 py-0.5 rounded bg-purple-500/15 text-purple-300 border border-purple-500/25 flex items-center gap-1">
                    <i data-lucide="sparkle" class="w-2.5 h-2.5"></i>
                    {{ reel.topic_cluster }}
                  </span>
                </div>

                <p class="text-sm font-semibold text-white leading-snug mb-2">
                  {{ reel.takeaway || 'Curated video guide & insights' }}
                </p>

                <div class="text-xs text-slate-400 mb-3 transition" :class="expandedReelUrls.includes(reel.url) ? '' : 'line-clamp-3'">
                  {{ reel.caption }}
                </div>
              </div>

              <div class="pt-3 border-t border-slate-800/80 flex items-center justify-between gap-2" @click.stop>
                <div class="flex items-center gap-2">
                  <a :href="reel.url" target="_blank" class="text-xs font-medium text-pink-400 hover:text-pink-300 flex items-center gap-1 transition">
                    <i data-lucide="external-link" class="w-3.5 h-3.5"></i>
                    <span>Open</span>
                  </a>
                  <button v-if="reel.video_analysis" @click="openAnalysisModal(reel)" class="text-xs font-medium text-emerald-400 hover:text-emerald-300 transition">
                    Analysis
                  </button>
                </div>

                <div class="flex items-center gap-1.5">
                  <button 
                    v-if="reel.analysis_status !== 'source_access_failed'"
                    @click="reanalyzeSingle(reel.url)" 
                    class="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition"
                    title="Re-analyze this Reel (Full Video)"
                  >
                    <i data-lucide="refresh-cw" class="w-3.5 h-3.5"></i>
                  </button>
                  <span 
                    v-else
                    class="px-2 py-1 rounded-lg bg-rose-950/60 border border-rose-800/50 text-[10px] text-rose-300 font-semibold"
                    title="Instagram returned an empty media response; re-analysis is disabled"
                  >
                    Locked
                  </span>

                  <button 
                    @click="copyLlmPrompt(reel)" 
                    class="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition"
                    title="Copy 8-Step Research Prompt"
                  >
                    <i data-lucide="copy" class="w-3.5 h-3.5"></i>
                  </button>

                  <button 
                    @click="openChatModal(reel)" 
                    class="px-2.5 py-1 rounded-lg bg-brand-600/90 hover:bg-brand-500 text-white text-xs font-semibold flex items-center gap-1 transition shadow-sm"
                  >
                    <i data-lucide="bot" class="w-3.5 h-3.5"></i>
                    <span>Ask AI</span>
                  </button>

                  <div class="relative">
                    <button @click.stop="toggleLibraryMenu(reel.url)" class="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition" title="Save to Library">
                      <i data-lucide="folder-plus" class="w-3.5 h-3.5"></i>
                    </button>
                    <div v-if="openLibraryMenuUrl === reel.url" class="absolute right-0 bottom-full mb-1 w-48 bg-surface-900 border border-slate-700 rounded-xl shadow-xl p-1.5 z-30">
                      <div class="text-[10px] uppercase font-bold text-slate-400 px-2 py-1">Save to Library</div>
                      <button 
                        v-for="lib in libraries" 
                        :key="lib.name"
                        @click.stop="toggleReelInLibrary(lib.name, reel.url)"
                        class="w-full text-left text-xs px-2 py-1.5 rounded-lg hover:bg-slate-800 flex items-center justify-between transition"
                      >
                        <span class="truncate">{{ lib.name }}</span>
                        <i v-if="reel.in_libraries && reel.in_libraries.includes(lib.name)" data-lucide="check" class="w-3.5 h-3.5 text-brand-400"></i>
                      </button>
                    </div>
                  </div>
                </div>
              </div>

            </div>
          </div>
        </div>

        <!-- FLOATING MULTI-REEL ACTION BAR -->
        <div v-if="selectedUrls.length > 0" class="fixed bottom-6 left-1/2 -translate-x-1/2 z-40 bg-surface-900/95 border border-purple-500/50 shadow-2xl rounded-2xl px-5 py-3 flex items-center gap-4 backdrop-blur">
          <div class="flex items-center gap-2">
            <span class="w-6 h-6 rounded-full bg-purple-600 text-white text-xs font-bold flex items-center justify-center">{{ selectedUrls.length }}</span>
            <span class="text-xs font-semibold text-slate-200">Reels Selected</span>
          </div>
          <div class="h-4 w-[1px] bg-slate-700"></div>
          <button @click="openSynthesizeModal" class="bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white text-xs font-semibold px-3.5 py-1.5 rounded-xl flex items-center gap-2 shadow-lg transition">
            <i data-lucide="file-text" class="w-4 h-4"></i>
            <span>Synthesize Implementation Plan</span>
          </button>
          <button @click="copyBatchLlmPrompt" class="bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold px-3.5 py-1.5 rounded-xl border border-slate-700 flex items-center gap-2 transition">
            <i data-lucide="copy" class="w-4 h-4 text-cyan-400"></i>
            <span>Copy Multi-Reel Prompt</span>
          </button>
          <button @click="clearSelection" class="text-xs text-slate-400 hover:text-white px-1">Clear</button>
        </div>

      </main>
    </div>

    <!-- PROVIDER SETTINGS MODAL -->
    <div v-if="providerModalOpen" class="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
      <div class="bg-surface-900 border border-slate-700 rounded-2xl w-full max-w-2xl p-6 shadow-2xl space-y-5 max-h-[85vh] overflow-y-auto">
        <div class="flex items-center justify-between border-b border-slate-800 pb-3">
          <div>
            <h3 class="text-sm font-bold text-white">AI Provider Settings</h3>
            <p class="text-xs text-slate-400">Configure video-capable AI providers. Keys are stored locally in protected secrets and never exposed.</p>
          </div>
          <button @click="providerModalOpen = false" class="text-slate-400 hover:text-white">✕</button>
        </div>

        <!-- EXISTING PROVIDERS -->
        <div class="space-y-2.5">
          <div v-for="(p, pid) in providersConfig.providers" :key="pid" class="bg-surface-800/70 border border-slate-700 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <div class="text-xs font-bold text-white flex items-center gap-2">
                <span>{{ p.name }}</span>
                <span v-if="providersConfig.active_provider === pid" class="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">Active</span>
                <span :class="p.has_api_key ? 'text-cyan-300' : 'text-rose-400'" class="text-[10px]">
                  {{ p.has_api_key ? 'Key Configured' : 'Missing Key' }}
                </span>
              </div>
              <div class="text-[11px] text-slate-400">Type: {{ p.type }} • Model: <span class="text-slate-200">{{ p.model }}</span> • Status: {{ p.connection_status }}</div>
            </div>
            <div class="flex items-center gap-2">
              <button @click="testProvider(pid)" class="px-2.5 py-1 rounded-lg bg-slate-700 hover:bg-slate-600 text-xs text-white">Test</button>
              <button v-if="providersConfig.active_provider !== pid" @click="activateProvider(pid)" class="px-2.5 py-1 rounded-lg bg-brand-600 hover:bg-brand-500 text-xs text-white">Set Active</button>
              <button @click="toggleProviderEnabled(pid, !p.enabled)" class="px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-300">
                {{ p.enabled ? 'Disable' : 'Enable' }}
              </button>
            </div>
          </div>
        </div>

        <!-- ADD / UPDATE PROVIDER FORM -->
        <div class="border-t border-slate-800 pt-4 space-y-3">
          <h4 class="text-xs font-bold uppercase text-slate-300">Add or Update Provider</h4>
          <div class="grid grid-cols-2 gap-3 text-xs">
            <input v-model="providerForm.id" placeholder="Provider ID (e.g. gemini)" class="bg-surface-800 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            <input v-model="providerForm.name" placeholder="Display Name (e.g. Google Gemini)" class="bg-surface-800 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            <select v-model="providerForm.type" class="bg-surface-800 border border-slate-700 rounded-lg px-3 py-2 text-white">
              <option value="gemini">Google Gemini (Native Video)</option>
              <option value="openai_compatible">OpenAI-Compatible (Video Capable)</option>
            </select>
            <input v-model="providerForm.model" placeholder="Model (e.g. gemini-3.8-flash)" class="bg-surface-800 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            <input v-model="providerForm.api_key" type="password" placeholder="API Key (leave blank to keep existing)" class="col-span-2 bg-surface-800 border border-slate-700 rounded-lg px-3 py-2 text-white" />
            <input v-if="providerForm.type === 'openai_compatible'" v-model="providerForm.base_url" placeholder="Base URL (e.g. https://.../v1)" class="col-span-2 bg-surface-800 border border-slate-700 rounded-lg px-3 py-2 text-white" />
          </div>
          <div class="flex justify-end">
            <button @click="saveProvider" class="bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold px-4 py-2 rounded-xl">Save Provider</button>
          </div>
        </div>
      </div>
    </div>

    <!-- FULL VIDEO ANALYSIS MODAL -->
    <div v-if="analysisModalOpen" class="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
      <div class="bg-surface-900 border border-emerald-700/50 rounded-2xl w-full max-w-3xl flex flex-col max-h-[85vh] shadow-2xl overflow-hidden">
        <div class="px-6 py-4 border-b border-slate-800 flex items-center justify-between">
          <div>
            <h3 class="text-sm font-bold text-white">Full-Video AI Analysis (@{{ activeAnalysisReel?.uploader }})</h3>
            <p class="text-xs text-slate-400">Model: {{ activeAnalysisReel?.analysis_model || 'N/A' }} • Completed: {{ activeAnalysisReel?.analysis_completed_at || 'N/A' }}</p>
          </div>
          <button @click="analysisModalOpen = false" class="text-slate-400 hover:text-white">✕</button>
        </div>
        <div class="flex-1 overflow-y-auto p-6 space-y-4 text-xs">
          <div v-if="activeAnalysisReel?.video_analysis" class="space-y-4">
            <div class="bg-surface-800/70 p-4 rounded-xl border border-slate-700">
              <div class="font-bold text-emerald-300 uppercase mb-1">A. Video Overview</div>
              <p><strong>Subject:</strong> {{ activeAnalysisReel.video_analysis.video_overview?.main_subject }}</p>
              <p><strong>Objective:</strong> {{ activeAnalysisReel.video_analysis.video_overview?.creator_objective }}</p>
              <p class="mt-1 text-slate-300">{{ activeAnalysisReel.video_analysis.video_overview?.detailed_summary }}</p>
            </div>
            <div class="bg-surface-800/70 p-4 rounded-xl border border-slate-700">
              <div class="font-bold text-cyan-300 uppercase mb-1">B. Visual & C. Audio Analysis</div>
              <p><strong>Spoken Audio:</strong> {{ activeAnalysisReel.video_analysis.audio_analysis?.spoken_explanations }}</p>
              <p class="mt-1"><strong>On-Screen Text/Code:</strong> {{ (activeAnalysisReel.video_analysis.visual_analysis?.on_screen_text_and_code || []).join(' | ') }}</p>
            </div>
            <div class="bg-surface-800/70 p-4 rounded-xl border border-slate-700">
              <div class="font-bold text-purple-300 uppercase mb-1">D. Tools & F. Implementation Guide</div>
              <p><strong>Tools:</strong> {{ (activeAnalysisReel.video_analysis.tools_and_technologies?.tool_names || []).join(', ') }}</p>
              <ul class="list-disc pl-5 mt-1 space-y-1 text-slate-300">
                <li v-for="(step, idx) in (activeAnalysisReel.video_analysis.implementation_guide?.step_by_step_workflow || [])" :key="idx">{{ step }}</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- SYNTHESIZE / IMPLEMENTATION PLAN MODAL -->
    <div v-if="synthesizeModalOpen" class="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
      <div class="bg-surface-900 border border-purple-700/60 rounded-2xl w-full max-w-3xl flex flex-col h-[700px] shadow-2xl overflow-hidden">
        <div class="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-surface-900">
          <div>
            <h3 class="text-sm font-bold text-white flex items-center gap-2">
              <i data-lucide="sparkles" class="w-4 h-4 text-purple-400"></i>
              Synthesized Implementation Plan ({{ selectedUrls.length }} Reels)
            </h3>
            <p class="text-xs text-slate-400">Generates comparative breakdown and execution plan following the 8 Research Instructions.</p>
          </div>
          <button @click="synthesizeModalOpen = false" class="text-slate-400 hover:text-white p-1">✕</button>
        </div>
        <div class="flex-1 overflow-y-auto p-6 space-y-4">
          <div v-if="synthesizing" class="py-20 flex flex-col items-center justify-center gap-3 text-slate-400">
            <div class="animate-spin rounded-full h-8 w-8 border-b-2 border-purple-500"></div>
            <p class="text-xs">Synthesizing plan across {{ selectedUrls.length }} selected reels...</p>
          </div>
          <div v-else class="space-y-4">
            <div class="flex items-center justify-between">
              <span class="text-xs font-bold uppercase text-purple-300">Generated Research Prompt & Synthesis</span>
              <button @click="copyText(synthesizedText)" class="text-xs font-semibold text-purple-400 hover:underline flex items-center gap-1">
                <i data-lucide="copy" class="w-3.5 h-3.5"></i>
                <span>Copy to Clipboard</span>
              </button>
            </div>
            <div class="bg-surface-800/80 border border-slate-700/80 rounded-xl p-4 text-xs text-slate-200 font-mono whitespace-pre-wrap leading-relaxed max-h-[500px] overflow-y-auto">
              {{ synthesizedText }}
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- CHAT MODAL -->
    <div v-if="chatModalOpen" class="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
      <div class="bg-surface-900 border border-slate-700 rounded-2xl w-full max-w-2xl flex flex-col h-[650px] shadow-2xl overflow-hidden">
        <div class="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-surface-900">
          <div>
            <h3 class="text-sm font-bold text-white flex items-center gap-2">
              <i data-lucide="bot" class="w-4 h-4 text-cyan-400"></i>
              Research Reel with AI ({{ analysisStatus.current_model || 'Gemini' }})
            </h3>
            <p class="text-xs text-slate-400 truncate max-w-md">@{{ activeChatReel?.uploader }}: {{ activeChatReel?.takeaway }}</p>
          </div>
          <button @click="chatModalOpen = false" class="text-slate-400 hover:text-white p-1">✕</button>
        </div>
        <div class="flex-1 overflow-y-auto p-5 space-y-4">
          <div class="bg-surface-800/70 border border-slate-700/60 p-3.5 rounded-xl text-xs space-y-2">
            <div class="font-semibold text-cyan-300">Reel Summary & Context:</div>
            <p class="text-slate-300"><strong>Takeaway:</strong> {{ activeChatReel?.takeaway }}</p>
            <p class="text-slate-400"><strong>Category:</strong> {{ activeChatReel?.category }} &gt; {{ activeChatReel?.subcategory }}</p>
          </div>
          <div v-for="(msg, i) in chatMessages" :key="i" :class="msg.role === 'user' ? 'flex justify-end' : 'flex justify-start'">
            <div :class="msg.role === 'user' ? 'bg-brand-600 text-white rounded-tr-none' : 'bg-surface-800 text-slate-200 border border-slate-700/80 rounded-tl-none'" class="max-w-[85%] rounded-2xl px-4 py-3 text-xs leading-relaxed whitespace-pre-wrap shadow">
              {{ msg.content }}
            </div>
          </div>
          <div v-if="chatLoading" class="flex justify-start">
            <div class="bg-surface-800 border border-slate-700 rounded-2xl px-4 py-2.5 text-xs text-slate-400 flex items-center gap-2">
              <div class="w-2 h-2 rounded-full bg-cyan-400 animate-ping"></div>
              <span>Analyzing reel concepts...</span>
            </div>
          </div>
        </div>
        <div class="p-4 border-t border-slate-800 bg-surface-900 flex items-center gap-2">
          <input v-model="userChatMessage" @keyup.enter="sendChatMessage" type="text" placeholder="Ask anything about this reel..." class="flex-1 bg-surface-800 border border-slate-700 rounded-xl px-4 py-2.5 text-xs text-white placeholder-slate-400 focus:outline-none focus:border-cyan-500" />
          <button @click="sendChatMessage" :disabled="!userChatMessage.trim() || chatLoading" class="bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white px-4 py-2.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition">
            <span>Send</span>
            <i data-lucide="send" class="w-3.5 h-3.5"></i>
          </button>
        </div>
      </div>
    </div>

    <!-- NEW LIBRARY MODAL -->
    <div v-if="libraryModalOpen" class="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm">
      <div class="bg-surface-900 border border-slate-700 rounded-2xl w-full max-w-sm p-6 shadow-2xl">
        <h3 class="text-sm font-bold text-white mb-2">Create Custom Library</h3>
        <p class="text-xs text-slate-400 mb-4">Name your collection conveniently (e.g. "AI Stack 2026", "CapCut Tricks").</p>
        <input v-model="newLibraryName" @keyup.enter="createLibrary" type="text" placeholder="Library name..." class="w-full bg-surface-800 border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-white mb-4 focus:outline-none focus:border-cyan-500" />
        <div class="flex items-center justify-end gap-2">
          <button @click="libraryModalOpen = false" class="px-3.5 py-2 text-xs text-slate-400 hover:text-white">Cancel</button>
          <button @click="createLibrary" class="bg-cyan-600 hover:bg-cyan-500 text-white px-4 py-2 text-xs font-semibold rounded-xl transition">Create</button>
        </div>
      </div>
    </div>

    <!-- NOTIFICATION TOAST -->
    <div v-if="toastMessage" class="fixed bottom-6 right-6 z-50 bg-cyan-600 text-white text-xs font-semibold px-4 py-3 rounded-xl shadow-xl flex items-center gap-2">
      <i data-lucide="check-circle-2" class="w-4 h-4"></i>
      <span>{{ toastMessage }}</span>
    </div>

  </div>

  <script>
    const { createApp, ref, computed, onMounted, nextTick } = Vue;

    createApp({
      setup() {
        const stats = ref({});
        const taxonomy = ref({});
        const libraries = ref([]);
        const reels = ref([]);
        const loading = ref(false);
        const analysisStatus = ref({});

        const activeView = ref('catalog');
        const activeCategory = ref('All');
        const activeSubcategory = ref('All');
        const activeCluster = ref(null);
        const activeLibrary = ref(null);
        const activeAnalysisFilter = ref('All');
        const activeErrorCategory = ref('All');
        const showErrorBreakdown = ref(true);
        const catalogSearch = ref('');
        const catalogOverview = ref(null);
        const catalogOverviewLoading = ref(false);
        const expandedReelUrls = ref([]);
        const openLibraryMenuUrl = ref(null);

        const knowledgeQuery = ref('');
        const followUpQuery = ref('');
        const lastRunQuery = ref('');
        const knowledgeResults = ref([]);
        const knowledgeLoading = ref(false);
        const ragStatus = ref({});
        const ragSyncing = ref(false);
        const ragCategoryScope = ref('All');
        const ragThread = ref([]);
        const suggestedQueries = [
          'How do I build AI agents and which tools or repos were shared?',
          'What Claude Code / subagent workflows are in my saved reels?',
          'Summarize the SaaS & startup ideas from my analyzed reels',
          'Which Python automation or scraping techniques were demonstrated?'
        ];

        const selectedUrls = ref([]);
        const synthesizeModalOpen = ref(false);
        const synthesizing = ref(false);
        const synthesizedText = ref('');

        const chatModalOpen = ref(false);
        const activeChatReel = ref(null);
        const chatMessages = ref([]);
        const userChatMessage = ref('');
        const chatLoading = ref(false);

        const providerModalOpen = ref(false);
        const providersConfig = ref({ active_provider: 'gemini', providers: {} });
        const providerForm = ref({ id: 'gemini', name: 'Google Gemini', type: 'gemini', model: 'gemini-3.8-flash', api_key: '', base_url: '', supports_video: true, enabled: true });

        const analysisModalOpen = ref(false);
        const activeAnalysisReel = ref(null);

        const libraryModalOpen = ref(false);
        const newLibraryName = ref('');
        const toastMessage = ref('');

        const subcategoriesForActiveCat = computed(() => {
          if (activeCategory.value === 'All' || !taxonomy.value.categories) return [];
          const catData = taxonomy.value.categories[activeCategory.value];
          return catData ? Object.keys(catData.subcategories) : [];
        });

        const showToast = (msg) => {
          toastMessage.value = msg;
          setTimeout(() => { toastMessage.value = ''; }, 3500);
        };

        const copyText = (txt) => {
          navigator.clipboard.writeText(txt);
          showToast('Copied to clipboard!');
        };

        const fetchStats = async () => {
          const res = await fetch('/api/stats');
          stats.value = await res.json();
        };

        const fetchAnalysisStatus = async () => {
          const res = await fetch('/api/analysis/status');
          analysisStatus.value = await res.json();
        };

        const fetchRagStatus = async () => {
          const res = await fetch('/api/rag/status');
          ragStatus.value = await res.json();
        };

        const syncRagEmbeddings = async () => {
          ragSyncing.value = true;
          try {
            const res = await fetch('/api/rag/index', { method: 'POST' });
            const data = await res.json();
            ragStatus.value = data;
            showToast(data.message || 'Vector index synced');
          } catch (e) {
            showToast('Vector sync failed: ' + e.message);
          } finally {
            ragSyncing.value = false;
          }
        };

        const fetchTaxonomy = async () => {
          const res = await fetch('/api/taxonomy');
          taxonomy.value = await res.json();
        };

        const fetchLibraries = async () => {
          const res = await fetch('/api/libraries');
          libraries.value = await res.json();
        };

        const fetchReels = async () => {
          loading.value = true;
          const params = new URLSearchParams();
          if (activeCategory.value !== 'All') params.append('category', activeCategory.value);
          if (activeSubcategory.value !== 'All') params.append('subcategory', activeSubcategory.value);
          if (activeCluster.value) params.append('topic_cluster', activeCluster.value);
          if (activeLibrary.value) params.append('library', activeLibrary.value);
          if (activeAnalysisFilter.value !== 'All') params.append('analysis_status', activeAnalysisFilter.value);
          if (activeErrorCategory.value !== 'All') params.append('error_category', activeErrorCategory.value);
          if (catalogSearch.value.trim()) params.append('search', catalogSearch.value.trim());

          try {
            const res = await fetch(`/api/reels?${params.toString()}`);
            const data = await res.json();
            reels.value = data.reels;
          } finally {
            loading.value = false;
            nextTick(() => { lucide.createIcons(); });
          }
        };

        let searchTimer = null;
        const debounceCatalogSearch = () => {
          clearTimeout(searchTimer);
          searchTimer = setTimeout(fetchReels, 250);
        };

        const controlAnalysis = async (action) => {
          const res = await fetch(`/api/analysis/${action}`, { method: 'POST' });
          const data = await res.json();
          showToast(data.message || 'Updated analysis queue');
          await fetchAnalysisStatus();
          fetchReels();
        };

        const reanalyzeSingle = async (url) => {
          const res = await fetch('/api/analysis/reanalyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url })
          });
          const data = await res.json();
          showToast(data.message);
          await fetchAnalysisStatus();
          fetchReels();
        };

        const reanalyzeAll = async () => {
          if (!confirm('Are you sure you want to re-analyze ALL Reels? This will queue every Reel for fresh full-video AI analysis.')) return;
          const res = await fetch('/api/analysis/reanalyze-all', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ confirm: true })
          });
          const data = await res.json();
          showToast(data.message);
          await fetchAnalysisStatus();
          fetchReels();
        };

        const openProviderModal = async () => {
          const res = await fetch('/api/providers');
          providersConfig.value = await res.json();
          providerModalOpen.value = true;
          nextTick(() => { lucide.createIcons(); });
        };

        const saveProvider = async () => {
          const res = await fetch('/api/providers', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(providerForm.value)
          });
          if (res.ok) {
            const data = await res.json();
            providersConfig.value = data.providers;
            providerForm.value.api_key = '';
            showToast('Provider saved securely');
            fetchAnalysisStatus();
          } else {
            const err = await res.json();
            alert(err.detail || 'Failed to save provider');
          }
        };

        const activateProvider = async (id) => {
          await fetch('/api/providers/activate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id })
          });
          await openProviderModal();
          fetchAnalysisStatus();
          showToast(`Active provider set to ${id}`);
        };

        const toggleProviderEnabled = async (id, enabled) => {
          await fetch('/api/providers/toggle', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id, enabled })
          });
          await openProviderModal();
        };

        const testProvider = async (id) => {
          try {
            const res = await fetch('/api/providers/test', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ id })
            });
            const data = await res.json();
            if (res.ok) showToast(data.message);
            else alert(data.detail || 'Connection test failed');
            await openProviderModal();
          } catch (e) {
            alert('Test failed: ' + e.message);
          }
        };

        const openAnalysisModal = (reel) => {
          activeAnalysisReel.value = reel;
          analysisModalOpen.value = true;
        };

        const runKnowledgeSearch = async (overrideQuery = null) => {
          const q = (overrideQuery !== null ? overrideQuery : knowledgeQuery.value).trim();
          if (!q) return;
          knowledgeLoading.value = true;
          lastRunQuery.value = q;
          try {
            const history = [];
            for (const turn of ragThread.value) {
              history.push({ role: 'user', content: turn.query });
              history.push({ role: 'assistant', content: turn.answer });
            }
            const res = await fetch('/api/rag/ask', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                query: q,
                category: ragCategoryScope.value === 'All' ? null : ragCategoryScope.value,
                top_k: 8,
                chat_history: history
              })
            });
            const data = await res.json();
            if (res.ok) {
              ragThread.value.push(data);
              knowledgeResults.value = data.sources || [];
            } else {
              showToast(data.detail || 'RAG query failed');
            }
          } finally {
            knowledgeLoading.value = false;
            nextTick(() => { lucide.createIcons(); });
          }
        };

        const askFollowUp = async () => {
          const q = followUpQuery.value.trim();
          if (!q) return;
          followUpQuery.value = '';
          await runKnowledgeSearch(q);
        };

        const clearRagThread = () => {
          ragThread.value = [];
          knowledgeResults.value = [];
          knowledgeQuery.value = '';
          followUpQuery.value = '';
        };

        const selectRagSources = (sources) => {
          selectedUrls.value = (sources || []).map(s => s.url).filter(Boolean);
          showToast(`Selected ${selectedUrls.value.length} cited source(s) for Plan Synthesis`);
        };

        const navigateToReelInCatalog = (src) => {
          activeView.value = 'catalog';
          activeCategory.value = 'All';
          activeSubcategory.value = 'All';
          activeCluster.value = null;
          activeLibrary.value = null;
          activeAnalysisFilter.value = 'All';
          activeErrorCategory.value = 'All';
          catalogSearch.value = src.shortcode || src.uploader || src.takeaway || '';
          fetchReels();
        };

        const handleCitationClick = (event, sources) => {
          const btn = event.target.closest('[data-cite]');
          if (!btn) return;
          const idx = parseInt(btn.getAttribute('data-cite'), 10);
          const src = (sources || []).find(s => s.citation_index === idx);
          if (src) {
            openAnalysisModal(src);
          }
        };

        const renderRagAnswer = (text) => {
          if (!text) return '';
          let html = text
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
          html = html
            .replace(/^### (.+)$/gm, '<h4 class="text-sm font-bold text-purple-300 mt-3 mb-1">$1</h4>')
            .replace(/^## (.+)$/gm, '<h3 class="text-base font-bold text-white mt-3 mb-1">$1</h3>')
            .replace(/\\*\\*(.+?)\\*\\*/g, '<strong class="text-white font-semibold">$1</strong>')
            .replace(/`([^`]+)`/g, '<code class="px-1.5 py-0.5 rounded bg-surface-800 text-cyan-300 font-mono text-xs">$1</code>')
            .replace(/^- (.+)$/gm, '<li class="ml-4 list-disc text-slate-200">$1</li>')
            .replace(/\\[(\\d+)\\]/g, '<button type="button" data-cite="$1" class="inline-flex items-center px-1.5 py-0.2 mx-0.5 rounded bg-purple-600/35 hover:bg-purple-500/60 text-purple-200 border border-purple-400/40 text-[11px] font-mono font-bold cursor-pointer transition">[$1]</button>')
            .replace(/\\n\\n/g, '<br><br>')
            .replace(/\\n/g, '<br>');
          return html;
        };

        const setAndRunQuery = (q) => {
          knowledgeQuery.value = q;
          runKnowledgeSearch(q);
        };

        const askCatalogOverview = async () => {
          const q = catalogSearch.value.trim();
          if (!q) {
            catalogOverview.value = null;
            return;
          }
          catalogOverviewLoading.value = true;
          try {
            const res = await fetch('/api/rag/ask', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                query: q,
                category: activeCategory.value === 'All' ? null : activeCategory.value,
                top_k: 8,
              })
            });
            const data = await res.json();
            if (res.ok) {
              catalogOverview.value = data;
              if (data.sources && data.sources.length > 0 && reels.value.length === 0) {
                reels.value = data.sources;
              }
            } else {
              showToast(data.detail || 'AI Overview failed');
            }
          } finally {
            catalogOverviewLoading.value = false;
            nextTick(() => { lucide.createIcons(); });
          }
        };

        const handleReelCardClick = (reel) => {
          openLibraryMenuUrl.value = null;
          if (reel && reel.video_analysis) {
            openAnalysisModal(reel);
            return;
          }
          const idx = expandedReelUrls.value.indexOf(reel.url);
          if (idx >= 0) expandedReelUrls.value.splice(idx, 1);
          else expandedReelUrls.value.push(reel.url);
        };

        const toggleLibraryMenu = (url) => {
          openLibraryMenuUrl.value = (openLibraryMenuUrl.value === url) ? null : url;
          nextTick(() => { lucide.createIcons(); });
        };

        const onAnalysisStatusChange = () => {
          if (activeAnalysisFilter.value !== 'unanalyzable') {
            activeErrorCategory.value = 'All';
          }
          fetchReels();
        };

        const selectCategory = (cat) => {
          activeCategory.value = cat;
          activeSubcategory.value = 'All';
          activeCluster.value = null;
          activeLibrary.value = null;
          activeErrorCategory.value = 'All';
          fetchReels();
        };

        const selectSubcategory = (sub) => {
          activeSubcategory.value = sub;
          fetchReels();
        };

        const selectCluster = (cluster) => {
          activeView.value = 'catalog';
          activeCategory.value = 'All';
          activeSubcategory.value = 'All';
          activeLibrary.value = null;
          activeAnalysisFilter.value = 'All';
          activeErrorCategory.value = 'All';
          activeCluster.value = cluster;
          fetchReels();
        };

        const selectLibrary = (libName) => {
          activeView.value = 'catalog';
          activeCategory.value = 'All';
          activeSubcategory.value = 'All';
          activeCluster.value = null;
          activeAnalysisFilter.value = 'All';
          activeErrorCategory.value = 'All';
          activeLibrary.value = libName;
          fetchReels();
        };

        const resetCatalogFilters = () => {
          activeCategory.value = 'All';
          activeSubcategory.value = 'All';
          activeCluster.value = null;
          activeLibrary.value = null;
          activeAnalysisFilter.value = 'All';
          activeErrorCategory.value = 'All';
          catalogSearch.value = '';
          catalogOverview.value = null;
          fetchReels();
        };

        const filterUnanalyzable = () => {
          activeView.value = 'catalog';
          activeCategory.value = 'All';
          activeSubcategory.value = 'All';
          activeCluster.value = null;
          activeLibrary.value = null;
          activeAnalysisFilter.value = 'unanalyzable';
          activeErrorCategory.value = 'All';
          fetchReels();
        };

        const filterByErrorCategory = (errCat) => {
          activeView.value = 'catalog';
          activeCategory.value = 'All';
          activeSubcategory.value = 'All';
          activeCluster.value = null;
          activeLibrary.value = null;
          activeAnalysisFilter.value = 'unanalyzable';
          activeErrorCategory.value = errCat;
          fetchReels();
        };

        const toggleSelectReel = (url) => {
          const idx = selectedUrls.value.indexOf(url);
          if (idx >= 0) selectedUrls.value.splice(idx, 1);
          else selectedUrls.value.push(url);
        };

        const selectAllKnowledge = () => {
          selectedUrls.value = knowledgeResults.value.map(r => r.url);
        };

        const clearSelection = () => {
          selectedUrls.value = [];
        };

        const copyLlmPrompt = async (reel) => {
          const res = await fetch('/api/research/prompt', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url: reel.url })
          });
          const data = await res.json();
          copyText(data.prompt);
        };

        const copyBatchLlmPrompt = async () => {
          if (selectedUrls.value.length === 0) return;
          const res = await fetch('/api/research/prompt', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ urls: selectedUrls.value })
          });
          const data = await res.json();
          copyText(data.prompt);
        };

        const openSynthesizeModal = async () => {
          if (selectedUrls.value.length === 0) return;
          synthesizeModalOpen.value = true;
          synthesizing.value = true;
          try {
            const res = await fetch('/api/research/synthesize-plan', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ reel_urls: selectedUrls.value })
            });
            const data = await res.json();
            synthesizedText.value = data.ai_synthesis ? `${data.ai_synthesis}\n\n=========================================\n${data.generated_prompt}` : data.generated_prompt;
          } finally {
            synthesizing.value = false;
            nextTick(() => { lucide.createIcons(); });
          }
        };

        const openChatModal = (reel) => {
          activeChatReel.value = reel;
          chatMessages.value = [
            {
              role: 'assistant',
              content: `Hello! I'm ready to help research this reel by @${reel.uploader || 'creator'}.\n\nWhat would you like to investigate or implement?`
            }
          ];
          chatModalOpen.value = true;
          nextTick(() => { lucide.createIcons(); });
        };

        const sendChatMessage = async () => {
          const text = userChatMessage.value.trim();
          if (!text || chatLoading.value) return;
          chatMessages.value.push({ role: 'user', content: text });
          userChatMessage.value = '';
          chatLoading.value = true;
          try {
            const res = await fetch('/api/chat', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ reel_url: activeChatReel.value.url, message: text, chat_history: chatMessages.value })
            });
            const data = await res.json();
            if (res.ok) chatMessages.value.push({ role: 'assistant', content: data.reply });
            else chatMessages.value.push({ role: 'assistant', content: `Notice: ${data.detail || 'Failed to get AI response'}` });
          } catch (e) {
            chatMessages.value.push({ role: 'assistant', content: `Error: ${e.message}` });
          } finally {
            chatLoading.value = false;
          }
        };

        const openNewLibraryModal = () => {
          newLibraryName.value = '';
          libraryModalOpen.value = true;
        };

        const createLibrary = async () => {
          if (!newLibraryName.value.trim()) return;
          const res = await fetch('/api/libraries', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: newLibraryName.value.trim() })
          });
          if (res.ok) {
            libraryModalOpen.value = false;
            showToast(`Created library '${newLibraryName.value}'`);
            await fetchLibraries();
            await fetchStats();
          } else {
            const err = await res.json();
            alert(err.detail || 'Could not create library');
          }
        };

        const deleteLibrary = async (name) => {
          if (!confirm(`Delete library "${name}"?`)) return;
          await fetch(`/api/libraries/${encodeURIComponent(name)}`, { method: 'DELETE' });
          if (activeLibrary.value === name) activeLibrary.value = null;
          await fetchLibraries();
          await fetchStats();
          fetchReels();
        };

        const toggleReelInLibrary = async (libName, reelUrl) => {
          const res = await fetch('/api/libraries/toggle', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ library_name: libName, reel_url: reelUrl })
          });
          const data = await res.json();
          showToast(`${data.action === 'added' ? 'Added to' : 'Removed from'} ${libName}`);
          await fetchLibraries();
          fetchReels();
        };

        const handleFileUpload = async (event) => {
          const file = event.target.files[0];
          if (!file) return;
          const formData = new FormData();
          formData.append('file', file);
          showToast('Merging new JSON into metadata.json...');
          try {
            const res = await fetch('/api/upload', { method: 'POST', body: formData });
            const data = await res.json();
            if (res.ok) {
              showToast(data.message);
              await Promise.all([fetchStats(), fetchAnalysisStatus()]);
              fetchReels();
            } else {
              alert(data.detail || 'Upload failed');
            }
          } catch (e) {
            alert('Upload failed: ' + e.message);
          }
        };

        onMounted(async () => {
          await Promise.all([fetchStats(), fetchAnalysisStatus(), fetchRagStatus(), fetchTaxonomy(), fetchLibraries()]);
          await fetchReels();
          lucide.createIcons();
          setInterval(async () => {
            const prev = analysisStatus.value.completed_reels;
            await fetchAnalysisStatus();
            if (analysisStatus.value.processing_status === 'running' || analysisStatus.value.completed_reels !== prev) {
              fetchReels();
              fetchStats();
            }
          }, 3000);
        });

        return {
          stats, taxonomy, libraries, reels, loading, analysisStatus,
          activeView, activeCategory, activeSubcategory, activeCluster, activeLibrary,
          activeAnalysisFilter, activeErrorCategory, showErrorBreakdown, catalogSearch, catalogOverview, catalogOverviewLoading, expandedReelUrls, openLibraryMenuUrl, subcategoriesForActiveCat,
          knowledgeQuery, followUpQuery, lastRunQuery, knowledgeResults, knowledgeLoading, suggestedQueries,
          ragStatus, ragSyncing, ragCategoryScope, ragThread,
          selectedUrls, synthesizeModalOpen, synthesizing, synthesizedText,
          chatModalOpen, activeChatReel, chatMessages, userChatMessage, chatLoading,
          providerModalOpen, providersConfig, providerForm,
          analysisModalOpen, activeAnalysisReel,
          libraryModalOpen, newLibraryName, toastMessage,
          debounceCatalogSearch, onAnalysisStatusChange, askCatalogOverview, handleReelCardClick, toggleLibraryMenu, controlAnalysis, reanalyzeSingle, reanalyzeAll,
          openProviderModal, saveProvider, activateProvider, toggleProviderEnabled, testProvider,
          openAnalysisModal, selectCategory, selectSubcategory, selectCluster, selectLibrary, resetCatalogFilters, filterUnanalyzable, filterByErrorCategory,
          runKnowledgeSearch, askFollowUp, clearRagThread, selectRagSources, navigateToReelInCatalog, handleCitationClick, renderRagAnswer, setAndRunQuery,
          syncRagEmbeddings, toggleSelectReel, selectAllKnowledge, clearSelection,
          copyLlmPrompt, copyBatchLlmPrompt, openSynthesizeModal, openChatModal, sendChatMessage,
          openNewLibraryModal, createLibrary, deleteLibrary, toggleReelInLibrary,
          handleFileUpload, copyText, fetchReels
        };
      }
    }).mount('#app');
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
