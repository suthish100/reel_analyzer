"""
database.py - SQLite + FTS5 Personal Knowledge Retrieval Database for ReelVault

Manages relational tables and FTS5 full-text indexing for Instagram Reels,
custom libraries, and natural language knowledge retrieval queries.
"""

import json
import os
import re
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import libsql
except ImportError:
    libsql = None

BASE_DIR = Path(__file__).parent.resolve()
DB_PATH = BASE_DIR / "reelvault.db"
METADATA_JSON = BASE_DIR / "metadata.json"
LIBRARIES_JSON = BASE_DIR / "libraries.json"


def is_turso_configured() -> bool:
    return bool(os.getenv("TURSO_DATABASE_URL") and os.getenv("TURSO_AUTH_TOKEN") and libsql is not None)


def get_db_connection():
    """
    Connects to Turso Cloud via libsql when TURSO_DATABASE_URL and TURSO_AUTH_TOKEN
    are present in the environment; otherwise falls back to local reelvault.db.
    """
    turso_url = os.getenv("TURSO_DATABASE_URL")
    turso_token = os.getenv("TURSO_AUTH_TOKEN")
    if turso_url and turso_token:
        if libsql is None:
            raise RuntimeError("libsql package is required when TURSO_DATABASE_URL is set.")
        return libsql.connect(database=turso_url, auth_token=turso_token)

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_database() -> None:
    """Initializes tables, FTS5 virtual table, and sync triggers."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Main Reels table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reels (
        url TEXT PRIMARY KEY,
        shortcode TEXT,
        uploader TEXT,
        original_creator TEXT,
        caption TEXT,
        description TEXT,
        accessibility_text TEXT,
        multimodal_summary TEXT,
        takeaway TEXT,
        category TEXT,
        subcategory TEXT,
        topic_cluster TEXT,
        tags TEXT, -- JSON array
        saved_date TEXT,
        post_timestamp INTEGER,
        duration REAL DEFAULT 0,
        view_count INTEGER,
        like_count INTEGER,
        comment_count INTEGER,
        thumbnail TEXT,
        meaningful_word_count INTEGER DEFAULT 0,
        flagged_multimodal INTEGER DEFAULT 0,
        multimodal_reason TEXT,
        status TEXT DEFAULT 'success',
        created_at TEXT,
        updated_at TEXT
    );
    """)

    # 2. Custom Libraries table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS libraries (
        name TEXT PRIMARY KEY,
        created_at TEXT
    );
    """)

    # 3. Many-to-Many Reel <-> Library relation
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reel_libraries (
        reel_url TEXT,
        library_name TEXT,
        added_at TEXT,
        PRIMARY KEY (reel_url, library_name),
        FOREIGN KEY (reel_url) REFERENCES reels(url) ON DELETE CASCADE,
        FOREIGN KEY (library_name) REFERENCES libraries(name) ON DELETE CASCADE
    );
    """)

    # 4. FTS5 Virtual Table for Instant Knowledge Retrieval
    cursor.execute("""
    CREATE VIRTUAL TABLE IF NOT EXISTS reels_fts USING fts5(
        url UNINDEXED,
        uploader,
        caption,
        description,
        takeaway,
        multimodal_summary,
        category,
        subcategory,
        topic_cluster,
        tags,
        tokenize='unicode61 remove_diacritics 2'
    );
    """)

    # 5. Triggers to automatically synchronize FTS5 index on INSERT, UPDATE, DELETE
    cursor.execute("""
    CREATE TRIGGER IF NOT EXISTS reels_ai AFTER INSERT ON reels BEGIN
        INSERT INTO reels_fts(url, uploader, caption, description, takeaway, multimodal_summary, category, subcategory, topic_cluster, tags)
        VALUES (new.url, new.uploader, new.caption, new.description, new.takeaway, new.multimodal_summary, new.category, new.subcategory, new.topic_cluster, new.tags);
    END;
    """)

    cursor.execute("""
    CREATE TRIGGER IF NOT EXISTS reels_ad AFTER DELETE ON reels BEGIN
        DELETE FROM reels_fts WHERE url = old.url;
    END;
    """)

    cursor.execute("""
    CREATE TRIGGER IF NOT EXISTS reels_au AFTER UPDATE ON reels BEGIN
        DELETE FROM reels_fts WHERE url = old.url;
        INSERT INTO reels_fts(url, uploader, caption, description, takeaway, multimodal_summary, category, subcategory, topic_cluster, tags)
        VALUES (new.url, new.uploader, new.caption, new.description, new.takeaway, new.multimodal_summary, new.category, new.subcategory, new.topic_cluster, new.tags);
    END;
    """)

    conn.commit()
    conn.close()


def migrate_from_json_if_needed() -> int:
    """Migrates existing metadata.json and libraries.json into SQLite if reels table is empty."""
    init_database()
    conn = get_db_connection()
    count = conn.execute("SELECT COUNT(*) FROM reels;").fetchone()[0]
    if count > 0:
        conn.close()
        return count

    if not METADATA_JSON.exists():
        conn.close()
        return 0

    print(f"[*] Migrating data from {METADATA_JSON} to SQLite database {DB_PATH}...")
    try:
        data = json.loads(METADATA_JSON.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Error reading {METADATA_JSON}: {e}")
        conn.close()
        return 0

    now = datetime.now(timezone.utc).isoformat()
    cursor = conn.cursor()
    migrated_count = 0

    for url, item in data.items():
        tags_json = json.dumps(item.get("tags") or [], ensure_ascii=False)
        flagged = 1 if item.get("flagged_multimodal") else 0

        cursor.execute("""
        INSERT OR REPLACE INTO reels (
            url, shortcode, uploader, original_creator, caption, description,
            accessibility_text, multimodal_summary, takeaway, category, subcategory,
            topic_cluster, tags, saved_date, post_timestamp, duration,
            view_count, like_count, comment_count, thumbnail, meaningful_word_count,
            flagged_multimodal, multimodal_reason, status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (
            url,
            item.get("shortcode") or "",
            item.get("uploader") or item.get("original_creator") or "unknown",
            item.get("original_creator") or "unknown",
            item.get("caption") or "",
            item.get("description") or "",
            item.get("accessibility_text") or "",
            item.get("multimodal_summary") or "",
            item.get("takeaway") or "",
            item.get("category") or "Uncategorized",
            item.get("subcategory") or "General",
            item.get("topic_cluster"),
            tags_json,
            item.get("saved_date") or "",
            item.get("post_timestamp") or 0,
            item.get("duration") or 0.0,
            item.get("view_count"),
            item.get("like_count"),
            item.get("comment_count"),
            item.get("thumbnail") or "",
            item.get("meaningful_word_count") or 0,
            flagged,
            item.get("multimodal_reason") or "",
            item.get("status") or "success",
            now,
            now
        ))
        migrated_count += 1

    # Migrate libraries
    if LIBRARIES_JSON.exists():
        try:
            libs = json.loads(LIBRARIES_JSON.read_text(encoding="utf-8"))
            for lib_name, urls in libs.items():
                cursor.execute("INSERT OR IGNORE INTO libraries (name, created_at) VALUES (?, ?);", (lib_name, now))
                for u in urls:
                    cursor.execute("INSERT OR IGNORE INTO reel_libraries (reel_url, library_name, added_at) VALUES (?, ?, ?);", (u, lib_name, now))
        except Exception as e:
            print(f"Error migrating libraries: {e}")

    conn.commit()
    conn.close()
    print(f"[+] Successfully migrated {migrated_count} reels into SQLite (reelvault.db) with FTS5 indexing.")
    return migrated_count


def row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    """Converts a SQLite row into a dict with parsed JSON fields."""
    d = dict(row)
    if "tags" in d and isinstance(d["tags"], str):
        try:
            d["tags"] = json.loads(d["tags"])
        except Exception:
            d["tags"] = []
    d["flagged_multimodal"] = bool(d.get("flagged_multimodal"))
    return d


# --- QUERY FUNCTIONS ---

def get_stats() -> Dict[str, Any]:
    """Calculates catalog metrics from SQLite."""
    conn = get_db_connection()
    cursor = conn.cursor()

    total_reels = cursor.execute("SELECT COUNT(*) FROM reels;").fetchone()[0]
    total_libs = cursor.execute("SELECT COUNT(*) FROM libraries;").fetchone()[0]

    # Categories count
    cat_rows = cursor.execute("SELECT category, COUNT(*) FROM reels GROUP BY category ORDER BY COUNT(*) DESC;").fetchall()
    categories_count = {row[0]: row[1] for row in cat_rows if row[0]}

    # Subcategories count
    sub_rows = cursor.execute("SELECT subcategory, COUNT(*) FROM reels GROUP BY subcategory ORDER BY COUNT(*) DESC;").fetchall()
    subcategories_count = {row[0]: row[1] for row in sub_rows if row[0]}

    # Topic Clusters count
    cluster_rows = cursor.execute("SELECT topic_cluster, COUNT(*) FROM reels WHERE topic_cluster IS NOT NULL AND topic_cluster != '' GROUP BY topic_cluster ORDER BY COUNT(*) DESC;").fetchall()
    clusters_count = {row[0]: row[1] for row in cluster_rows}

    conn.close()

    return {
        "total_reels": total_reels,
        "total_libraries": total_libs,
        "categories_count": categories_count,
        "subcategories_count": subcategories_count,
        "clusters_count": clusters_count,
    }


def list_reels(
    category: Optional[str] = None,
    subcategory: Optional[str] = None,
    topic_cluster: Optional[str] = None,
    library: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 500,
    offset: int = 0
) -> Dict[str, Any]:
    """Retrieves reels with flexible filtering and library association."""
    conn = get_db_connection()
    cursor = conn.cursor()

    query_parts = ["SELECT r.* FROM reels r"]
    params = []

    if library:
        query_parts.append("JOIN reel_libraries rl ON r.url = rl.reel_url WHERE rl.library_name = ?")
        params.append(library)
    else:
        query_parts.append("WHERE 1=1")

    if category and category != "All":
        query_parts.append("AND r.category = ?")
        params.append(category)

    if subcategory and subcategory != "All":
        query_parts.append("AND r.subcategory = ?")
        params.append(subcategory)

    if topic_cluster and topic_cluster != "All":
        query_parts.append("AND r.topic_cluster = ?")
        params.append(topic_cluster)

    if search:
        query_parts.append("AND (r.caption LIKE ? OR r.uploader LIKE ? OR r.takeaway LIKE ? OR r.tags LIKE ?)")
        term = f"%{search.strip()}%"
        params.extend([term, term, term, term])

    # Count total matching
    count_sql = " ".join(query_parts).replace("SELECT r.*", "SELECT COUNT(*)")
    total_matching = cursor.execute(count_sql, params).fetchone()[0]

    # Add sort and pagination
    query_parts.append("ORDER BY r.saved_date DESC LIMIT ? OFFSET ?;")
    params.extend([limit, offset])

    rows = cursor.execute(" ".join(query_parts), params).fetchall()
    reels = [row_to_dict(r) for r in rows]

    # Attach library memberships
    if reels:
        urls = [r["url"] for r in reels]
        placeholders = ",".join("?" * len(urls))
        lib_rows = cursor.execute(
            f"SELECT reel_url, library_name FROM reel_libraries WHERE reel_url IN ({placeholders});",
            urls
        ).fetchall()
        url_to_libs = defaultdict(list)
        for r_url, lib_name in lib_rows:
            url_to_libs[r_url].append(lib_name)

        for r in reels:
            r["in_libraries"] = url_to_libs.get(r["url"], [])

    conn.close()
    return {
        "total_matching": total_matching,
        "limit": limit,
        "offset": offset,
        "reels": reels
    }


def search_knowledge_fts(query: str, limit: int = 25) -> List[Dict[str, Any]]:
    """
    Advanced Knowledge Search using SQLite FTS5 with BM25 ranking and snippet generation.
    Enables answering questions like:
    - 'Which Reels teach me how to build AI agents?'
    - 'Show me every Reel mentioning Claude subagents'
    - 'Python automation tutorials'
    - 'Building SaaS products'
    """
    if not query or not query.strip():
        return []

    conn = get_db_connection()
    cursor = conn.cursor()

    cleaned = re.sub(r"[^\w\s*\"-]", " ", query).strip()
    tokens = cleaned.split()
    if not tokens:
        conn.close()
        return []

    # Build FTS match expression: token1* AND token2* (or exact phrases)
    fts_tokens = []
    for t in tokens:
        # Ignore common filler words for better recall
        if t.lower() in {"show", "me", "find", "all", "which", "reels", "reel", "video", "videos", "saved", "contain", "related", "to", "how", "do", "i", "the", "a", "an", "teach"}:
            continue
        fts_tokens.append(f'"{t}"*')

    if not fts_tokens:
        fts_tokens = [f'"{t}"*' for t in tokens]

    match_expr = " AND ".join(fts_tokens)

    sql = """
    SELECT 
        r.*,
        bm25(reels_fts) as rank,
        snippet(reels_fts, 2, '<mark class="bg-amber-500/30 text-amber-200 px-1 rounded">', '</mark>', '...', 15) as caption_snippet,
        snippet(reels_fts, 4, '<mark class="bg-amber-500/30 text-amber-200 px-1 rounded">', '</mark>', '...', 15) as takeaway_snippet
    FROM reels_fts
    JOIN reels r ON reels_fts.url = r.url
    WHERE reels_fts MATCH ?
    ORDER BY rank
    LIMIT ?;
    """

    try:
        rows = cursor.execute(sql, (match_expr, limit)).fetchall()
    except sqlite3.OperationalError:
        # Fallback to simple OR query if strict AND query fails
        fallback_expr = " OR ".join(fts_tokens)
        try:
            rows = cursor.execute(sql, (fallback_expr, limit)).fetchall()
        except Exception:
            rows = []

    results = []
    for row in rows:
        item = row_to_dict(row)
        item["search_rank"] = round(row["rank"], 3) if "rank" in row.keys() else 0
        item["caption_snippet"] = row["caption_snippet"] if "caption_snippet" in row.keys() else ""
        item["takeaway_snippet"] = row["takeaway_snippet"] if "takeaway_snippet" in row.keys() else ""
        results.append(item)

    conn.close()
    return results


def get_reels_by_urls(urls: List[str]) -> List[Dict[str, Any]]:
    """Fetches full reel records for an exact list of URLs."""
    if not urls:
        return []
    conn = get_db_connection()
    cursor = conn.cursor()
    placeholders = ",".join("?" * len(urls))
    rows = cursor.execute(f"SELECT * FROM reels WHERE url IN ({placeholders});", urls).fetchall()
    items = [row_to_dict(r) for r in rows]
    conn.close()
    return items


def upsert_reel(record: Dict[str, Any]) -> None:
    """Inserts or updates a reel record in SQLite."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()

    tags_json = json.dumps(record.get("tags") or [], ensure_ascii=False) if isinstance(record.get("tags"), list) else "[]"
    flagged = 1 if record.get("flagged_multimodal") else 0

    cursor.execute("""
    INSERT OR REPLACE INTO reels (
        url, shortcode, uploader, original_creator, caption, description,
        accessibility_text, multimodal_summary, takeaway, category, subcategory,
        topic_cluster, tags, saved_date, post_timestamp, duration,
        view_count, like_count, comment_count, thumbnail, meaningful_word_count,
        flagged_multimodal, multimodal_reason, status, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (
        record["url"],
        record.get("shortcode") or "reel",
        record.get("uploader") or record.get("original_creator") or "unknown",
        record.get("original_creator") or "unknown",
        record.get("caption") or "",
        record.get("description") or "",
        record.get("accessibility_text") or "",
        record.get("multimodal_summary") or "",
        record.get("takeaway") or "",
        record.get("category") or "Uncategorized",
        record.get("subcategory") or "General",
        record.get("topic_cluster"),
        tags_json,
        record.get("saved_date") or "",
        record.get("post_timestamp") or 0,
        record.get("duration") or 0.0,
        record.get("view_count"),
        record.get("like_count"),
        record.get("comment_count"),
        record.get("thumbnail") or "",
        record.get("meaningful_word_count") or 0,
        flagged,
        record.get("multimodal_reason") or "",
        record.get("status") or "success",
        record.get("created_at") or now,
        now
    ))
    conn.commit()
    conn.close()


def get_libraries() -> List[Dict[str, Any]]:
    """Returns all custom libraries with item counts."""
    conn = get_db_connection()
    cursor = conn.cursor()
    rows = cursor.execute("""
        SELECT l.name, COUNT(rl.reel_url) as count 
        FROM libraries l
        LEFT JOIN reel_libraries rl ON l.name = rl.library_name
        GROUP BY l.name
        ORDER BY l.name ASC;
    """).fetchall()
    res = [{"name": r[0], "count": r[1]} for r in rows]
    conn.close()
    return res


def create_library(name: str) -> None:
    conn = get_db_connection()
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("INSERT INTO libraries (name, created_at) VALUES (?, ?);", (name, now))
    conn.commit()
    conn.close()


def delete_library(name: str) -> None:
    conn = get_db_connection()
    conn.execute("DELETE FROM libraries WHERE name = ?;", (name,))
    conn.commit()
    conn.close()


def toggle_reel_in_library(lib_name: str, url: str) -> str:
    conn = get_db_connection()
    cursor = conn.cursor()
    # Ensure library exists
    cursor.execute("INSERT OR IGNORE INTO libraries (name, created_at) VALUES (?, ?);", (lib_name, datetime.now(timezone.utc).isoformat()))

    existing = cursor.execute("SELECT 1 FROM reel_libraries WHERE reel_url = ? AND library_name = ?;", (url, lib_name)).fetchone()
    if existing:
        cursor.execute("DELETE FROM reel_libraries WHERE reel_url = ? AND library_name = ?;", (url, lib_name))
        action = "removed"
    else:
        cursor.execute("INSERT INTO reel_libraries (reel_url, library_name, added_at) VALUES (?, ?, ?);", (url, lib_name, datetime.now(timezone.utc).isoformat()))
        action = "added"

    conn.commit()
    conn.close()
    return action


if __name__ == "__main__":
    count = migrate_from_json_if_needed()
    print(f"Total reels indexed in SQLite: {count}")
    test_search = search_knowledge_fts("Claude subagents", limit=3)
    print(f"\nFTS5 search for 'Claude subagents' found {len(test_search)} reels:")
    for r in test_search:
        print(f" - @{r['uploader']}: {r['takeaway']} (Score: {r['search_rank']})")
