"""
rag_engine.py - Hybrid RAG & Perplexity-Style Research Engine for ReelVault

Indexes all analyzed Reels (captions, takeaways, tags, and full 8-section
video_analysis reports) and answers user questions with grounded synthesis,
inline [1], [2] citations, and direct navigation back to source Reels.

Retrieval combines:
1. BM25 lexical scoring + field boosts (always available, zero-latency).
2. Dense Gemini vector embeddings cached in rag_index.json (when Gemini key is configured).
"""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import storage
from ai_providers import ProviderError, get_provider_instance

RAG_INDEX_PATH = storage.BASE_DIR / "rag_index.json"
KNOWLEDGE_BASE_PATH = storage.BASE_DIR / "knowledge_base.json"

# Latest Gemini models tried in order for Research & Knowledge synthesis
RESEARCH_GEMINI_MODELS = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
)

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "reel",
    "reels", "saved", "show", "tell", "that", "the", "their", "them", "these",
    "this", "to", "use", "using", "video", "videos", "what", "when", "where",
    "which", "who", "why", "with", "you", "your", "about", "all", "find",
}


def _tokenize(text: str) -> List[str]:
    tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9_+#.-]{2,}", text or "")]
    filtered = [t for t in tokens if t not in STOP_WORDS]
    return filtered or tokens


def _flatten_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (int, float, bool)):
        return str(val)
    if isinstance(val, list):
        return "\n".join(_flatten_value(item) for item in val if item is not None)
    if isinstance(val, dict):
        parts = []
        for k, v in val.items():
            flat = _flatten_value(v)
            if flat:
                parts.append(f"{k}: {flat}")
        return "\n".join(parts)
    return str(val)


def is_reel_analyzed(rec: Dict[str, Any]) -> bool:
    """Returns True if the reel has completed analysis or a populated video_analysis report."""
    if rec.get("analysis_status") == "completed":
        return True
    va = rec.get("video_analysis")
    return isinstance(va, dict) and len(va) > 0


def build_reel_sections(rec: Dict[str, Any]) -> Dict[str, str]:
    """Extracts named text sections from a reel record and its video_analysis report."""
    va = rec.get("video_analysis") if isinstance(rec.get("video_analysis"), dict) else {}
    sections: Dict[str, str] = {}

    meta_parts = [
        f"Creator: @{rec.get('uploader') or 'unknown'}",
        f"Category: {rec.get('category') or 'Uncategorized'} / {rec.get('subcategory') or 'General'}",
    ]
    if rec.get("topic_cluster"):
        meta_parts.append(f"Topic Cluster: {rec.get('topic_cluster')}")
    if rec.get("tags"):
        meta_parts.append("Tags: " + ", ".join(str(t) for t in rec.get("tags", [])))
    sections["Metadata & Tags"] = "\n".join(meta_parts)

    if rec.get("takeaway"):
        sections["Core Takeaway"] = str(rec["takeaway"])
    if rec.get("caption"):
        sections["Caption"] = str(rec["caption"])
    if rec.get("multimodal_summary"):
        sections["Multimodal Summary"] = str(rec["multimodal_summary"])

    section_map = [
        ("video_overview", "Video Overview"),
        ("tools_and_technologies", "Tools & Technologies"),
        ("practical_knowledge", "Practical Knowledge"),
        ("implementation_guide", "Implementation Guide"),
        ("audio_analysis", "Audio & Spoken Content"),
        ("visual_analysis", "Visual Scenes & Text"),
        ("observed_vs_inferred", "Observed vs Inferred"),
    ]
    for key, label in section_map:
        if key in va and va[key]:
            flat = _flatten_value(va[key]).strip()
            if flat:
                sections[label] = flat

    return sections


def build_reel_document(rec: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
    """Builds the full indexable text document and section map for an analyzed reel."""
    sections = build_reel_sections(rec)
    full_text = "\n\n".join(f"[{name}]\n{body}" for name, body in sections.items())
    return full_text, sections


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_rag_index() -> Dict[str, Any]:
    if storage.is_turso_enabled():
        data = storage.load_rag_embeddings()
        if data.get("entries"):
            return data
        if RAG_INDEX_PATH.exists():
            try:
                local = json.loads(RAG_INDEX_PATH.read_text(encoding="utf-8"))
                if isinstance(local, dict) and isinstance(local.get("entries"), dict) and local["entries"]:
                    storage.save_rag_embeddings_batch(local.get("model"), local["entries"])
                    return local
            except Exception:
                pass
        return data

    if not RAG_INDEX_PATH.exists():
        return {"model": None, "entries": {}}
    try:
        data = json.loads(RAG_INDEX_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
    except Exception:
        pass
    return {"model": None, "entries": {}}


def save_rag_index(index_data: Dict[str, Any]) -> None:
    if storage.is_turso_enabled():
        storage.save_rag_embeddings_batch(index_data.get("model"), index_data.get("entries", {}))
        return
    tmp_path = RAG_INDEX_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(index_data, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(RAG_INDEX_PATH)


def _get_gemini_client():
    cfg = storage.load_providers_config()
    gem_cfg = cfg.get("providers", {}).get("gemini", {})
    api_key = storage.get_provider_api_key("gemini")
    if not api_key or not gem_cfg.get("enabled", True):
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def _embed_texts(client: Any, texts: List[str]) -> Tuple[List[List[float]], str]:
    """Generates embeddings using Gemini embedding models with fallback."""
    last_err: Optional[Exception] = None
    for model_name in ("gemini-embedding-001", "gemini-embedding-2"):
        try:
            resp = client.models.embed_content(model=model_name, contents=texts)
            embeddings = [list(e.values) for e in resp.embeddings]
            return embeddings, model_name
        except Exception as exc:
            last_err = exc
            if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                raise
            continue
    raise RuntimeError(f"No Gemini embedding model available: {last_err}")


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def build_unified_knowledge_base() -> Dict[str, Any]:
    """
    Consolidates every analyzed reel's metadata and full 8-section video_analysis
    into one unified Knowledge Base data holder (knowledge_base.json locally, and
    reelvault_kv['knowledge_base'] when Turso is enabled).
    """
    from datetime import datetime, timezone

    db = storage.load_metadata()
    docs: List[Dict[str, Any]] = []
    for url, rec in db.items():
        if not is_reel_analyzed(rec):
            continue
        clean = storage.ensure_analysis_defaults(rec)
        doc_text, sections = build_reel_document(clean)
        docs.append({
            "url": url,
            "shortcode": clean.get("shortcode") or "",
            "uploader": clean.get("uploader") or "Unknown",
            "category": clean.get("category") or "Uncategorized",
            "subcategory": clean.get("subcategory") or "General",
            "topic_cluster": clean.get("topic_cluster"),
            "tags": clean.get("tags") or [],
            "saved_date": clean.get("saved_date") or "",
            "takeaway": clean.get("takeaway") or "",
            "caption": clean.get("caption") or "",
            "multimodal_summary": clean.get("multimodal_summary") or "",
            "video_analysis": clean.get("video_analysis") or {},
            "sections": sections,
            "indexed_text": doc_text,
            "content_hash": _content_hash(doc_text),
        })

    kb = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_analyzed_reels": len(docs),
        "reels": docs,
    }
    if storage.is_turso_enabled():
        storage._turso_set_kv("knowledge_base", kb)
    else:
        tmp = KNOWLEDGE_BASE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(kb, ensure_ascii=False), encoding="utf-8")
        tmp.replace(KNOWLEDGE_BASE_PATH)
    return kb


def load_unified_knowledge_base(auto_refresh: bool = True) -> Dict[str, Any]:
    """
    Loads the unified Knowledge Base data holder, automatically rebuilding it
    if missing or if new analyzed reels were added to metadata.
    """
    db = storage.load_metadata()
    expected_count = sum(1 for r in db.values() if is_reel_analyzed(r))

    kb: Optional[Dict[str, Any]] = None
    if storage.is_turso_enabled():
        kb = storage._turso_get_kv("knowledge_base", None)
    elif KNOWLEDGE_BASE_PATH.exists():
        try:
            kb = json.loads(KNOWLEDGE_BASE_PATH.read_text(encoding="utf-8"))
        except Exception:
            kb = None

    if not isinstance(kb, dict) or not isinstance(kb.get("reels"), list):
        return build_unified_knowledge_base()

    if auto_refresh and len(kb["reels"]) != expected_count:
        return build_unified_knowledge_base()

    return kb


def get_rag_status() -> Dict[str, Any]:
    db = storage.load_metadata()
    analyzed = [r for r in db.values() if is_reel_analyzed(r)]
    idx = load_rag_index()
    entries = idx.get("entries", {})

    embedded_current = 0
    for rec in analyzed:
        url = rec.get("url", "")
        doc_text, _ = build_reel_document(rec)
        ch = _content_hash(doc_text)
        if url in entries and entries[url].get("hash") == ch and entries[url].get("embedding"):
            embedded_current += 1

    return {
        "total_reels": len(db),
        "analyzed_reels": len(analyzed),
        "embedded_reels": embedded_current,
        "embedding_model": idx.get("model"),
        "vector_ready": embedded_current > 0,
        "has_gemini_key": bool(storage.get_provider_api_key("gemini")),
        "knowledge_base_file": "Turso:reelvault_kv[knowledge_base]" if storage.is_turso_enabled() else str(KNOWLEDGE_BASE_PATH.name),
        "research_model": RESEARCH_GEMINI_MODELS[0],
    }


def _build_embedding_text(rec: Dict[str, Any], sections: Dict[str, str]) -> str:
    """Builds a compact, high-signal text representation (~2400 chars) for free-tier embedding limits."""
    priority_keys = [
        "Metadata & Tags",
        "Core Takeaway",
        "Video Overview",
        "Tools & Technologies",
        "Practical Knowledge",
        "Implementation Guide",
        "Caption",
    ]
    parts = []
    for k in priority_keys:
        if k in sections and sections[k]:
            parts.append(f"[{k}]\n{sections[k]}")
    joined = "\n\n".join(parts)
    return joined[:2400]


def sync_embeddings(batch_size: int = 8, max_items: int = 300) -> Dict[str, Any]:
    """Incrementally computes and caches Gemini embeddings for analyzed reels, saving per batch."""
    import time as _time

    client = _get_gemini_client()
    if client is None:
        return {
            "ok": False,
            "message": "Gemini API key not configured; BM25 + TF-IDF RAG remains active.",
            **get_rag_status(),
        }

    db = storage.load_metadata()
    idx = load_rag_index()
    entries = idx.setdefault("entries", {})

    pending: List[Tuple[str, str, str]] = []
    for url, rec in db.items():
        if not is_reel_analyzed(rec):
            continue
        doc_text, sections = build_reel_document(rec)
        ch = _content_hash(doc_text)
        existing = entries.get(url)
        if not existing or existing.get("hash") != ch or not existing.get("embedding"):
            pending.append((url, ch, _build_embedding_text(rec, sections)))

    newly_embedded = 0
    used_model = idx.get("model")
    rate_limit_note = ""
    for i in range(0, min(len(pending), max_items), batch_size):
        batch = pending[i : i + batch_size]
        texts = [item[2] for item in batch]
        try:
            vecs, model_name = _embed_texts(client, texts)
        except Exception as exc:
            if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                _time.sleep(2.0)
                try:
                    vecs, model_name = _embed_texts(client, texts)
                except Exception:
                    rate_limit_note = " (paused on Gemini free-tier embedding token/min quota; cached progress saved)"
                    break
            else:
                rate_limit_note = f" (stopped: {exc})"
                break

        used_model = model_name
        batch_map = {}
        for (url, ch, _), vec in zip(batch, vecs):
            entry = {"hash": ch, "embedding": vec}
            entries[url] = entry
            batch_map[url] = entry
            newly_embedded += 1
        idx["model"] = used_model
        if storage.is_turso_enabled():
            storage.save_rag_embeddings_batch(used_model, batch_map)
        else:
            save_rag_index(idx)

    return {
        "ok": True,
        "newly_embedded": newly_embedded,
        "message": f"Synced {newly_embedded} reel embedding(s) using {used_model or 'BM25'}{rate_limit_note}.",
        **get_rag_status(),
    }


def _compute_bm25_scores(query_tokens: List[str], docs_tokens: List[List[str]]) -> List[float]:
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    avgdl = sum(len(d) for d in docs_tokens) / max(1, n_docs)
    k1 = 1.5
    b = 0.75

    df: Counter = Counter()
    for d in docs_tokens:
        for t in set(d):
            df[t] += 1

    scores = []
    for d in docs_tokens:
        dl = len(d) or 1
        tf = Counter(d)
        s = 0.0
        for qt in query_tokens:
            if qt not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            freq = tf[qt]
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            s += idf * ((freq * (k1 + 1.0)) / denom)
        scores.append(s)
    return scores


def retrieve_relevant_reels(
    query: str,
    top_k: int = 8,
    category: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], str, int]:
    """
    Retrieves the top_k most relevant analyzed reels using hybrid BM25 + vector
    similarity (when embeddings are available). Returns (results, retrieval_mode, total_indexed).
    """
    kb = load_unified_knowledge_base(auto_refresh=True)
    candidates: List[Dict[str, Any]] = []
    for doc in kb.get("reels", []):
        if category and category != "All" and doc.get("category") != category:
            continue
        doc_text = doc.get("indexed_text") or ""
        sections = doc.get("sections") or {}
        candidates.append({
            "record": doc,
            "doc_text": doc_text,
            "sections": sections,
            "tokens": _tokenize(doc_text),
            "hash": doc.get("content_hash") or _content_hash(doc_text),
        })

    total_indexed = len(candidates)
    if total_indexed == 0:
        return [], "none", 0

    query_tokens = _tokenize(query)
    bm25_scores = _compute_bm25_scores(query_tokens, [c["tokens"] for c in candidates])

    # Field-level exact boost for takeaway, tags, and tools
    for i, c in enumerate(candidates):
        rec = c["record"]
        takeaway_l = (rec.get("takeaway") or "").lower()
        tags_l = " ".join(str(t) for t in (rec.get("tags") or [])).lower()
        tools_l = (c["sections"].get("Tools & Technologies") or "").lower()
        boost = 0.0
        for qt in query_tokens:
            if qt in takeaway_l:
                boost += 1.5
            if qt in tags_l:
                boost += 1.2
            if qt in tools_l:
                boost += 1.2
        bm25_scores[i] += boost

    # Optional vector similarity if embeddings exist and query can be embedded
    idx = load_rag_index()
    entries = idx.get("entries", {})
    vector_scores: Optional[List[float]] = None
    retrieval_mode = "bm25"

    has_any_vec = any(
        (c["record"].get("url", "") in entries)
        and entries[c["record"]["url"]].get("hash") == c["hash"]
        and entries[c["record"]["url"]].get("embedding")
        for c in candidates
    )
    if has_any_vec:
        client = _get_gemini_client()
        if client is not None:
            try:
                q_vecs, _ = _embed_texts(client, [query])
                q_vec = q_vecs[0]
                vector_scores = []
                for c in candidates:
                    entry = entries.get(c["record"].get("url", ""))
                    if entry and entry.get("hash") == c["hash"] and entry.get("embedding"):
                        vector_scores.append(_cosine_similarity(q_vec, entry["embedding"]))
                    else:
                        vector_scores.append(0.0)
                retrieval_mode = "hybrid_vector_bm25"
            except Exception:
                vector_scores = None

    # Rank fusion (RRF when vector_scores present, otherwise normalized BM25)
    bm25_order = sorted(range(total_indexed), key=lambda i: bm25_scores[i], reverse=True)
    bm25_rank = {idx_i: rank for rank, idx_i in enumerate(bm25_order, start=1)}

    if vector_scores is not None:
        vec_order = sorted(range(total_indexed), key=lambda i: vector_scores[i], reverse=True)
        vec_rank = {idx_i: rank for rank, idx_i in enumerate(vec_order, start=1)}
        combined = []
        for i in range(total_indexed):
            rrf = (1.0 / (40 + bm25_rank[i])) + (1.2 / (40 + vec_rank[i]))
            combined.append((i, rrf))
    else:
        max_bm25 = max(bm25_scores) if bm25_scores else 1.0
        combined = [
            (i, (bm25_scores[i] / max_bm25) if max_bm25 > 0 else 0.0)
            for i in range(total_indexed)
        ]

    combined.sort(key=lambda x: x[1], reverse=True)

    results = []
    for i, score in combined[:top_k]:
        # Skip completely irrelevant zero-score docs in pure BM25 mode
        if retrieval_mode == "bm25" and bm25_scores[i] <= 0.0:
            continue
        c = candidates[i]
        rec = c["record"]
        matched_sections = [
            sec_name
            for sec_name, sec_body in c["sections"].items()
            if any(qt in sec_body.lower() for qt in query_tokens)
        ]
        snippet = (
            rec.get("video_analysis", {}).get("video_overview", {}).get("detailed_summary")
            or rec.get("takeaway")
            or rec.get("caption")
            or ""
        )
        if len(snippet) > 260:
            snippet = snippet[:260] + "..."
        results.append({
            "record": rec,
            "doc_text": c["doc_text"],
            "sections": c["sections"],
            "score": round(float(score), 4),
            "matched_sections": matched_sections[:4],
            "snippet": snippet,
        })

    return results, retrieval_mode, total_indexed


def _build_perplexity_prompt(
    query: str,
    retrieved: List[Dict[str, Any]],
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    source_blocks = []
    for idx, item in enumerate(retrieved, start=1):
        rec = item["record"]
        # Trim very long visual scene lists while keeping overview, tools, practical & implementation
        doc = item["doc_text"]
        if len(doc) > 3200:
            doc = doc[:3200] + "\n...[truncated]"
        source_blocks.append(
            f"=== SOURCE [{idx}] ===\n"
            f"URL: {rec.get('url')}\n"
            f"Creator: @{rec.get('uploader') or 'unknown'}\n"
            f"Category: {rec.get('category')} > {rec.get('subcategory')}\n"
            f"{doc}\n"
        )

    history_block = ""
    if chat_history:
        recent = chat_history[-6:]
        lines = [f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in recent]
        history_block = "PREVIOUS CONVERSATION:\n" + "\n".join(lines) + "\n\n"

    return (
        "You are ReelVault Research AI, a Perplexity-style grounded research assistant over the user's "
        "personal library of analyzed Instagram Reels.\n\n"
        "STRICT RULES:\n"
        "1. Answer the user's question using ONLY the retrieved Reel analysis reports below.\n"
        "2. Cite your sources inline immediately after facts, tools, steps, or claims using [1], [2], etc. "
        "matching the SOURCE numbers below. Combine citations like [1][3] when multiple reels support a point.\n"
        "3. Never invent facts or URLs not present in the sources. If the retrieved reels only partially answer "
        "the question, state clearly what is covered and what is missing.\n"
        "4. Format your response cleanly in Markdown with:\n"
        "   - A concise **Direct Answer** paragraph\n"
        "   - **Key Findings & Workflows** (bullet points with inline [n] citations)\n"
        "   - **Tools, Repos & Techniques Mentioned** (if applicable, with [n] citations)\n\n"
        f"{history_block}"
        f"USER QUESTION: {query}\n\n"
        "RETRIEVED ANALYZED REELS:\n\n"
        + "\n".join(source_blocks)
    )


def _extractive_fallback_answer(query: str, retrieved: List[Dict[str, Any]], reason: str) -> str:
    if not retrieved:
        return (
            f"No analyzed reels matched **\"{query}\"**.\n\n"
            "Try broader keywords or check that your target reels have completed AI analysis."
        )
    lines = [
        f"> *Note: Live AI synthesis is currently unavailable ({reason}). Showing grounded findings directly from your analyzed reels:*\n",
        "### Relevant Findings from Your Analyzed Reels\n",
    ]
    for idx, item in enumerate(retrieved, start=1):
        rec = item["record"]
        takeaway = rec.get("takeaway") or item["snippet"]
        lines.append(f"- **@{rec.get('uploader') or 'unknown'}** ({rec.get('category')}): {takeaway} [{idx}]")
    return "\n".join(lines)


def _generate_research_answer(prompt: str) -> Tuple[str, str]:
    """
    Generates a grounded Research & Knowledge answer using the latest available
    Gemini model (falling back cleanly on 503/429/404), or the active provider.
    """
    client = _get_gemini_client()
    if client is not None:
        last_exc: Optional[Exception] = None
        for model_name in RESEARCH_GEMINI_MODELS:
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                text = (resp.text or "").strip()
                if text:
                    return text, f"gemini:{model_name}"
            except Exception as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc

    provider = get_provider_instance()
    return provider.generate_text(prompt), f"{provider.provider_id}:{provider.model}"


def ask_knowledge_base(
    query: str,
    top_k: int = 8,
    category: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Executes a full RAG pipeline: retrieves top_k analyzed reels, synthesizes
    a Perplexity-style cited answer, and returns structured source metadata for navigation.
    """
    retrieved, retrieval_mode, total_indexed = retrieve_relevant_reels(
        query=query,
        top_k=top_k,
        category=category,
    )

    sources = []
    for idx, item in enumerate(retrieved, start=1):
        rec = item["record"]
        sources.append({
            "citation_index": idx,
            "url": rec.get("url"),
            "shortcode": rec.get("shortcode") or "",
            "uploader": rec.get("uploader") or "Unknown",
            "category": rec.get("category") or "Uncategorized",
            "subcategory": rec.get("subcategory") or "General",
            "takeaway": rec.get("takeaway") or "",
            "relevance_score": item["score"],
            "matched_sections": item["matched_sections"],
            "snippet": item["snippet"],
            "has_video_analysis": isinstance(rec.get("video_analysis"), dict) and bool(rec.get("video_analysis")),
            "video_analysis": rec.get("video_analysis"),
            "caption": rec.get("caption") or "",
            "tags": rec.get("tags") or [],
            "saved_date": rec.get("saved_date") or "",
        })

    if not retrieved:
        return {
            "status": "success",
            "query": query,
            "answer": _extractive_fallback_answer(query, [], "no matching reels"),
            "sources": [],
            "total_indexed_reels": total_indexed,
            "retrieval_mode": retrieval_mode,
            "model_used": None,
        }

    model_used = None
    try:
        prompt = _build_perplexity_prompt(query, retrieved, chat_history=chat_history)
        answer, model_used = _generate_research_answer(prompt)
    except (ProviderError, Exception) as exc:
        answer = _extractive_fallback_answer(query, retrieved, str(exc))

    return {
        "status": "success",
        "query": query,
        "answer": answer,
        "sources": sources,
        "total_indexed_reels": total_indexed,
        "retrieval_mode": retrieval_mode,
        "model_used": model_used,
    }
