import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

CACHE_DB_DEFAULT = "./sifter_cache.db"


def _epoch_seconds() -> int:
    return int(time.time())


def _cache_db_path() -> str:
    return os.getenv("SIFTER_CACHE_DB", "").strip() or CACHE_DB_DEFAULT


@contextmanager
def _db_connection() -> Any:
    db_path = _cache_db_path()
    if db_path != ":memory:":
        Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_schema(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS metadata_cache (
            namespace TEXT NOT NULL,
            cache_key TEXT NOT NULL,
            value_json TEXT NOT NULL,
            expires_at INTEGER NOT NULL,
            PRIMARY KEY (namespace, cache_key)
        )
        """
    )


def get_cached_json(namespace: str, cache_key: str) -> Any | None:
    safe_namespace = namespace.strip()
    safe_key = cache_key.strip()
    if not safe_namespace or not safe_key:
        return None

    with _db_connection() as conn:
        row = conn.execute(
            "SELECT value_json, expires_at FROM metadata_cache WHERE namespace = ? AND cache_key = ?",
            (safe_namespace, safe_key),
        ).fetchone()

    if not row or _epoch_seconds() > int(row["expires_at"]):
        return None

    try:
        return json.loads(row["value_json"])
    except (TypeError, json.JSONDecodeError):
        return None


def get_cached_many(namespace: str, cache_keys: list[str]) -> dict[str, Any]:
    """Fetch many keys over one connection; returns only live, parseable hits."""
    safe_namespace = namespace.strip()
    keys = list(dict.fromkeys(k.strip() for k in cache_keys if k.strip()))
    if not safe_namespace or not keys:
        return {}

    now = _epoch_seconds()
    hits: dict[str, Any] = {}
    with _db_connection() as conn:
        # SQLite caps bound variables (999 on old builds), so chunk the IN list.
        for start in range(0, len(keys), 500):
            chunk = keys[start : start + 500]
            marks = ",".join("?" * len(chunk))
            rows = conn.execute(
                "SELECT cache_key, value_json FROM metadata_cache "
                f"WHERE namespace = ? AND expires_at >= ? AND cache_key IN ({marks})",
                (safe_namespace, now, *chunk),
            )
            for row in rows:
                try:
                    hits[row["cache_key"]] = json.loads(row["value_json"])
                except (TypeError, json.JSONDecodeError):
                    continue
    return hits


def set_cached_many(
    namespace: str, items: dict[str, Any], ttl_seconds: int
) -> None:
    safe_namespace = namespace.strip()
    expires_at = _epoch_seconds() + max(0, int(ttl_seconds))
    rows = [
        (safe_namespace, key.strip(), json.dumps(value, separators=(",", ":")), expires_at)
        for key, value in items.items()
        if key.strip()
    ]
    if not safe_namespace or not rows:
        return

    with _db_connection() as conn:
        conn.executemany(
            """
            INSERT INTO metadata_cache (namespace, cache_key, value_json, expires_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(namespace, cache_key) DO UPDATE SET
                value_json = excluded.value_json,
                expires_at = excluded.expires_at
            """,
            rows,
        )


def set_cached_json(
    namespace: str, cache_key: str, value: Any, ttl_seconds: int
) -> None:
    safe_namespace = namespace.strip()
    safe_key = cache_key.strip()
    if not safe_namespace or not safe_key:
        return

    expires_at = _epoch_seconds() + max(0, int(ttl_seconds))
    with _db_connection() as conn:
        conn.execute(
            """
            INSERT INTO metadata_cache (namespace, cache_key, value_json, expires_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(namespace, cache_key) DO UPDATE SET
                value_json = excluded.value_json,
                expires_at = excluded.expires_at
            """,
            (
                safe_namespace,
                safe_key,
                json.dumps(value, separators=(",", ":")),
                expires_at,
            ),
        )
