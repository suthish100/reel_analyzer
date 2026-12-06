"""
storage.py - Dual-Mode Persistence (Turso Cloud / Atomic Local JSON) & Secrets

When TURSO_DATABASE_URL and TURSO_AUTH_TOKEN are configured, stores all
Reel records, libraries, provider configs, queue state, and RAG embeddings in
Turso Cloud (via libsql) with an in-memory read-through cache for speed.
When Turso env vars are absent (local dev / unit tests), falls back to atomic
local JSON files and safely initializes missing files on startup.
"""

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import libsql
except ImportError:
    libsql = None

BASE_DIR = Path(__file__).parent.resolve()
METADATA_PATH = BASE_DIR / "metadata.json"
LIBRARIES_PATH = BASE_DIR / "libraries.json"
PROVIDERS_PATH = BASE_DIR / "providers_config.json"
SECRETS_PATH = BASE_DIR / ".secrets.json"
QUEUE_STATE_PATH = BASE_DIR / "queue_state.json"

_db_lock = threading.RLock()
_turso_initialized = False
_metadata_cache: Optional[Dict[str, Dict[str, Any]]] = None
_kv_cache: Dict[str, Any] = {}


def is_turso_enabled() -> bool:
    return bool(os.getenv("TURSO_DATABASE_URL") and os.getenv("TURSO_AUTH_TOKEN") and libsql is not None)


def reset_turso_cache() -> None:
    """Clears in-memory Turso caches (useful in tests or manual refresh)."""
    global _turso_initialized, _metadata_cache, _kv_cache
    with _db_lock:
        _turso_initialized = False
        _metadata_cache = None
        _kv_cache = {}


def _get_turso_conn():
    url = os.getenv("TURSO_DATABASE_URL")
    token = os.getenv("TURSO_AUTH_TOKEN")
    if not url or not token or libsql is None:
        raise RuntimeError("Turso credentials or libsql SDK missing.")
    return libsql.connect(database=url, auth_token=token)


def _ensure_turso_tables() -> None:
    global _turso_initialized
    if _turso_initialized or not is_turso_enabled():
        return
    conn = _get_turso_conn()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reel_records (
                url TEXT PRIMARY KEY,
                data_json TEXT NOT NULL,
                updated_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reelvault_kv (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_embeddings (
                url TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                model TEXT,
                embedding_json TEXT NOT NULL,
                updated_at TEXT
            )
            """
        )
        conn.commit()
        _turso_initialized = True
    finally:
        conn.close()


def _atomic_write_json(path: Path, data: Any) -> None:
    """Writes JSON atomically using a temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    serialized = json.dumps(data, indent=2, ensure_ascii=False)
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            return default
        return json.loads(content)
    except Exception:
        return default


def ensure_local_files_initialized() -> None:
    """Safely initializes missing local JSON files so fresh/ephemeral deployments never crash."""
    with _db_lock:
        if is_turso_enabled():
            _ensure_turso_tables()
            return
        if not METADATA_PATH.exists():
            _atomic_write_json(METADATA_PATH, {})
        if not LIBRARIES_PATH.exists():
            _atomic_write_json(LIBRARIES_PATH, {})


def _turso_get_kv(key: str, default: Any) -> Any:
    _ensure_turso_tables()
    if key in _kv_cache:
        return _kv_cache[key]
    conn = _get_turso_conn()
    try:
        row = conn.execute("SELECT value_json FROM reelvault_kv WHERE key = ?", (key,)).fetchone()
        if row and row[0]:
            val = json.loads(row[0])
            _kv_cache[key] = val
            return val
    finally:
        conn.close()
    return default


def _turso_set_kv(key: str, value: Any) -> None:
    _ensure_turso_tables()
    now = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(value, ensure_ascii=False)
    conn = _get_turso_conn()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO reelvault_kv (key, value_json, updated_at) VALUES (?, ?, ?)",
            (key, payload, now),
        )
        conn.commit()
        _kv_cache[key] = value
    finally:
        conn.close()


# --- METADATA PERSISTENCE ---

def load_metadata() -> Dict[str, Dict[str, Any]]:
    global _metadata_cache
    with _db_lock:
        if is_turso_enabled():
            if _metadata_cache is not None:
                return _metadata_cache
            _ensure_turso_tables()
            conn = _get_turso_conn()
            try:
                rows = conn.execute("SELECT url, data_json FROM reel_records").fetchall()
                loaded: Dict[str, Dict[str, Any]] = {}
                for url, data_json in rows:
                    try:
                        loaded[url] = json.loads(data_json)
                    except Exception:
                        continue
            finally:
                conn.close()

            if not loaded and METADATA_PATH.exists():
                local_data = _read_json(METADATA_PATH, {})
                if isinstance(local_data, dict) and local_data:
                    save_metadata(local_data)
                    return _metadata_cache or local_data

            _metadata_cache = loaded
            return _metadata_cache

        data = _read_json(METADATA_PATH, {})
        if isinstance(data, list):
            return {item["url"]: item for item in data if isinstance(item, dict) and "url" in item}
        return data if isinstance(data, dict) else {}


def save_metadata(data: Dict[str, Dict[str, Any]]) -> None:
    global _metadata_cache
    with _db_lock:
        if is_turso_enabled():
            _ensure_turso_tables()
            now = datetime.now(timezone.utc).isoformat()
            prev = _metadata_cache or {}

            removed = list(set(prev.keys()) - set(data.keys()))
            changed_items = [
                (url, json.dumps(rec, ensure_ascii=False), now)
                for url, rec in data.items()
                if prev.get(url) != rec
            ]

            batch_size = 25
            if removed:
                conn = _get_turso_conn()
                try:
                    for i in range(0, len(removed), batch_size):
                        for url in removed[i : i + batch_size]:
                            conn.execute("DELETE FROM reel_records WHERE url = ?", (url,))
                        conn.commit()
                finally:
                    conn.close()

            for i in range(0, len(changed_items), batch_size):
                chunk = changed_items[i : i + batch_size]
                for attempt in range(2):
                    conn = _get_turso_conn()
                    try:
                        conn.executemany(
                            "INSERT OR REPLACE INTO reel_records (url, data_json, updated_at) VALUES (?, ?, ?)",
                            chunk,
                        )
                        conn.commit()
                        break
                    except Exception:
                        if attempt == 1:
                            raise
                    finally:
                        conn.close()

            _metadata_cache = dict(data)
            return

        _atomic_write_json(METADATA_PATH, data)


def get_reel(url: str) -> Optional[Dict[str, Any]]:
    with _db_lock:
        db = load_metadata()
        return db.get(url)


def upsert_reel(url: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    """Compatibly extends/updates a single reel record without discarding existing fields."""
    global _metadata_cache
    with _db_lock:
        db = load_metadata()
        existing = db.get(url, {"url": url})
        merged = {**existing, **updates}
        if is_turso_enabled():
            _ensure_turso_tables()
            now = datetime.now(timezone.utc).isoformat()
            conn = _get_turso_conn()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO reel_records (url, data_json, updated_at) VALUES (?, ?, ?)",
                    (url, json.dumps(merged, ensure_ascii=False), now),
                )
                conn.commit()
                if _metadata_cache is None:
                    _metadata_cache = {}
                _metadata_cache[url] = merged
            finally:
                conn.close()
            return merged

        db[url] = merged
        save_metadata(db)
        return merged


def ensure_analysis_defaults(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensures backward compatibility for existing metadata.json records.
    Does not overwrite existing fields or mark multimodal_summary as completed.
    """
    defaults = {
        "analysis_status": "pending",
        "analysis_provider": None,
        "analysis_model": None,
        "analysis_started_at": None,
        "analysis_completed_at": None,
        "analysis_attempts": 0,
        "analysis_error": None,
        "video_analysis": None,
        "last_processed_stage": None,
    }
    updated = dict(record)
    for k, v in defaults.items():
        if k not in updated:
            updated[k] = v
    return updated


def recover_stale_records() -> int:
    """
    Checkpoint recovery on startup:
    Any record stuck in 'streaming', 'downloading', 'downloaded', or 'analyzing'
    is reset to 'pending' so it will be resumed cleanly. Completed records are untouched.
    """
    with _db_lock:
        ensure_local_files_initialized()
        db = load_metadata()
        recovered = 0
        changed = False
        for url, rec in db.items():
            rec_with_defaults = ensure_analysis_defaults(rec)
            if rec_with_defaults is not rec and len(rec_with_defaults) != len(rec):
                db[url] = rec_with_defaults
                changed = True

            status = db[url].get("analysis_status")
            if status in ("streaming", "downloading", "downloaded", "analyzing"):
                db[url]["analysis_status"] = "pending"
                db[url]["analysis_error"] = "Recovered from interrupted processing stage."
                recovered += 1
                changed = True

        if changed:
            save_metadata(db)
        return recovered


# --- LIBRARIES PERSISTENCE ---

def load_libraries() -> Dict[str, List[str]]:
    with _db_lock:
        if is_turso_enabled():
            data = _turso_get_kv("libraries", None)
            if data is None and LIBRARIES_PATH.exists():
                local_libs = _read_json(LIBRARIES_PATH, {})
                if isinstance(local_libs, dict):
                    _turso_set_kv("libraries", local_libs)
                    return local_libs
            return data if isinstance(data, dict) else {}

        data = _read_json(LIBRARIES_PATH, {})
        if not data:
            return {}
        return data if isinstance(data, dict) else {}


def save_libraries(libs: Dict[str, List[str]]) -> None:
    with _db_lock:
        if is_turso_enabled():
            _turso_set_kv("libraries", libs)
            return
        _atomic_write_json(LIBRARIES_PATH, libs)


def get_libraries_summary() -> List[Dict[str, Any]]:
    with _db_lock:
        libs = load_libraries()
        return [{"name": name, "count": len(urls), "urls": urls} for name, urls in sorted(libs.items())]


def create_library(name: str) -> None:
    with _db_lock:
        libs = load_libraries()
        if name in libs:
            raise ValueError(f"Library '{name}' already exists")
        libs[name] = []
        save_libraries(libs)


def delete_library(name: str) -> None:
    with _db_lock:
        libs = load_libraries()
        if name in libs:
            del libs[name]
            save_libraries(libs)


def toggle_reel_in_library(lib_name: str, url: str) -> str:
    with _db_lock:
        libs = load_libraries()
        if lib_name not in libs:
            libs[lib_name] = []
        if url in libs[lib_name]:
            libs[lib_name].remove(url)
            action = "removed"
        else:
            libs[lib_name].append(url)
            action = "added"
        save_libraries(libs)
        return action


# --- QUEUE STATE PERSISTENCE ---

def load_queue_state() -> Dict[str, Any]:
    with _db_lock:
        default = {
            "status": "idle",  # idle, running, paused, completed, error
            "pause_reason": None,
            "current_reel_url": None,
            "last_successful_at": None,
            "most_recent_error": None,
            "updated_at": None,
        }
        if is_turso_enabled():
            state = _turso_get_kv("queue_state", None)
            if state is None:
                state = _read_json(QUEUE_STATE_PATH, dict(default))
            state = dict(state) if isinstance(state, dict) else dict(default)
        else:
            state = _read_json(QUEUE_STATE_PATH, dict(default))
        for k, v in default.items():
            if k not in state:
                state[k] = v
        return state


def save_queue_state(updates: Dict[str, Any]) -> Dict[str, Any]:
    with _db_lock:
        state = load_queue_state()
        state.update(updates)
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        if is_turso_enabled():
            _turso_set_kv("queue_state", state)
            return state
        _atomic_write_json(QUEUE_STATE_PATH, state)
        return state


# --- PROVIDER CONFIG & SECRETS ISOLATION ---

def _get_windows_env_key(var_name: str) -> Optional[str]:
    val = os.getenv(var_name)
    if val:
        return val
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            val, _ = winreg.QueryValueEx(key, var_name)
            if val:
                os.environ[var_name] = val
                return val
    except Exception:
        pass
    return None


def _load_secrets() -> Dict[str, str]:
    with _db_lock:
        data = _read_json(SECRETS_PATH, {})
        return data if isinstance(data, dict) else {}


def _save_secrets(secrets: Dict[str, str]) -> None:
    with _db_lock:
        _atomic_write_json(SECRETS_PATH, secrets)


def get_provider_api_key(provider_id: str) -> Optional[str]:
    """Retrieves API key from protected local secrets or environment variables."""
    secrets = _load_secrets()
    if provider_id in secrets and secrets[provider_id]:
        return secrets[provider_id]

    env_map = {
        "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "google_gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "openai_compatible": ["OPENAI_API_KEY"],
    }
    candidates = env_map.get(provider_id.lower(), [f"{provider_id.upper()}_API_KEY"])
    for env_var in candidates:
        key = _get_windows_env_key(env_var)
        if key:
            return key
    return None


def set_provider_api_key(provider_id: str, api_key: str) -> None:
    """Stores API key in protected local secrets file (never in metadata.json or config)."""
    with _db_lock:
        secrets = _load_secrets()
        secrets[provider_id] = api_key.strip()
        _save_secrets(secrets)


def load_providers_config() -> Dict[str, Any]:
    """Loads non-secret provider configurations."""
    with _db_lock:
        default = {
            "active_provider": "gemini",
            "providers": {
                "gemini": {
                    "id": "gemini",
                    "name": "Google Gemini",
                    "type": "gemini",
                    "model": "gemini-3.5-flash-lite",
                    "enabled": True,
                    "supports_video": True,
                    "base_url": None,
                    "last_tested_at": None,
                    "connection_status": "untested",
                }
            }
        }
        if is_turso_enabled():
            cfg = _turso_get_kv("providers_config", None)
            if cfg is None and PROVIDERS_PATH.exists():
                local_cfg = _read_json(PROVIDERS_PATH, default)
                if isinstance(local_cfg, dict) and "providers" in local_cfg:
                    _turso_set_kv("providers_config", local_cfg)
                    return local_cfg
            if not isinstance(cfg, dict) or "providers" not in cfg:
                return default
            return cfg

        cfg = _read_json(PROVIDERS_PATH, default)
        if "providers" not in cfg:
            cfg = default
        return cfg


def save_providers_config(cfg: Dict[str, Any]) -> None:
    with _db_lock:
        if is_turso_enabled():
            _turso_set_kv("providers_config", cfg)
            return
        _atomic_write_json(PROVIDERS_PATH, cfg)


def get_sanitized_providers_config() -> Dict[str, Any]:
    """Returns provider configs with NO raw API keys exposed."""
    cfg = load_providers_config()
    sanitized_providers = {}
    for pid, pdata in cfg.get("providers", {}).items():
        key = get_provider_api_key(pid)
        sanitized_providers[pid] = {
            **pdata,
            "has_api_key": bool(key),
            "configuration_status": "configured" if key else "missing_api_key",
        }
    return {
        "active_provider": cfg.get("active_provider"),
        "providers": sanitized_providers,
    }


# --- RAG EMBEDDINGS PERSISTENCE ---

def load_rag_embeddings() -> Dict[str, Any]:
    """Loads cached RAG embeddings from Turso (when configured) or local rag_index.json."""
    with _db_lock:
        if is_turso_enabled():
            if "rag_embeddings" in _kv_cache:
                return _kv_cache["rag_embeddings"]
            _ensure_turso_tables()
            conn = _get_turso_conn()
            try:
                rows = conn.execute("SELECT url, content_hash, model, embedding_json FROM rag_embeddings").fetchall()
                entries: Dict[str, Any] = {}
                model_name = None
                for url, ch, mdl, emb_json in rows:
                    try:
                        entries[url] = {"hash": ch, "embedding": json.loads(emb_json)}
                        if mdl:
                            model_name = mdl
                    except Exception:
                        continue
                data = {"model": model_name, "entries": entries}
                _kv_cache["rag_embeddings"] = data
                return data
            finally:
                conn.close()
        return {"model": None, "entries": {}}


def save_rag_embeddings_batch(model_name: Optional[str], items: Dict[str, Dict[str, Any]]) -> None:
    """Upserts a batch of RAG embeddings to Turso in small Hrana-safe chunks."""
    with _db_lock:
        if not is_turso_enabled():
            return
        _ensure_turso_tables()
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            (url, entry["hash"], model_name, json.dumps(entry["embedding"]), now)
            for url, entry in items.items()
        ]
        batch_size = 10
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
            conn = _get_turso_conn()
            try:
                conn.executemany(
                    "INSERT OR REPLACE INTO rag_embeddings (url, content_hash, model, embedding_json, updated_at) VALUES (?, ?, ?, ?, ?)",
                    chunk,
                )
                conn.commit()
            finally:
                conn.close()
        cached = _kv_cache.setdefault("rag_embeddings", {"model": model_name, "entries": {}})
        cached["model"] = model_name
        cached["entries"].update(items)
