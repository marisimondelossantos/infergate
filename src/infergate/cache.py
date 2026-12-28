"""SQLite-backed semantic cache with SHA-256 exact fast path and cosine lookup."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import struct
import time
from pathlib import Path
from types import TracebackType

from infergate.embedder import Embedder, cosine_similarity
from infergate.models import ChatCompletionResponse

_WS_RE = re.compile(r"\s+")


def _normalize_prompt(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _hash_key(scope_key: str, normalized_prompt: str) -> str:
    return hashlib.sha256(f"{scope_key}\x00{normalized_prompt}".encode()).hexdigest()


def _pack_vec(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vec(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


class SemanticCache:
    """TTL-aware exact + embedding semantic response cache persisted in SQLite."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        *,
        similarity_threshold: float = 0.90,
    ) -> None:
        if not 0.5 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.5 and 1.0.")
        self.similarity_threshold = similarity_threshold
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS cache_entries (
                exact_key TEXT PRIMARY KEY,
                scope_key TEXT NOT NULL,
                prompt_text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                response_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_cache_scope ON cache_entries(scope_key, expires_at);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the SQLite connection."""
        self._conn.close()

    def __enter__(self) -> SemanticCache:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _prune(self, now: float) -> None:
        self._conn.execute("DELETE FROM cache_entries WHERE expires_at <= ?", (now,))
        self._conn.commit()

    def lookup(
        self,
        prompt_text: str,
        scope_key: str,
        embedder: Embedder,
        *,
        now: float | None = None,
    ) -> tuple[ChatCompletionResponse, float] | None:
        """Return (cached_response, similarity) on exact or semantic hit, else None."""
        ts = time.time() if now is None else now
        self._prune(ts)
        norm = _normalize_prompt(prompt_text)
        exact_key = _hash_key(scope_key, norm)

        row = self._conn.execute(
            "SELECT response_json FROM cache_entries WHERE exact_key = ? AND expires_at > ?",
            (exact_key, ts),
        ).fetchone()
        if row is not None:
            return ChatCompletionResponse.model_validate_json(str(row["response_json"])), 1.0

        # shortcut: linear scan over active SQLite cache rows (<10K entries); swap to Redis/HNSW
        rows = self._conn.execute(
            "SELECT embedding, response_json FROM cache_entries "
            "WHERE scope_key = ? AND expires_at > ?",
            (scope_key, ts),
        ).fetchall()
        if not rows:
            return None

        query_vec = embedder.embed([norm])[0]
        best_sim = -1.0
        best_json: str | None = None
        for r in rows:
            stored_vec = _unpack_vec(bytes(r["embedding"]))
            if len(stored_vec) != len(query_vec):
                continue
            sim = cosine_similarity(query_vec, stored_vec)
            if sim > best_sim:
                best_sim = sim
                best_json = str(r["response_json"])

        if best_json is not None and best_sim >= self.similarity_threshold:
            return ChatCompletionResponse.model_validate_json(best_json), round(best_sim, 4)
        return None

    def store(
        self,
        prompt_text: str,
        scope_key: str,
        response: ChatCompletionResponse,
        embedder: Embedder,
        *,
        ttl_seconds: float = 3600.0,
        now: float | None = None,
    ) -> None:
        """Store a response in the semantic cache with TTL expiry."""
        ts = time.time() if now is None else now
        norm = _normalize_prompt(prompt_text)
        exact_key = _hash_key(scope_key, norm)
        vec = embedder.embed([norm])[0]
        payload = json.dumps(response.model_dump(), ensure_ascii=False)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO cache_entries
                (exact_key, scope_key, prompt_text, embedding, response_json,
                 created_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (exact_key, scope_key, norm, _pack_vec(vec), payload, ts, ts + ttl_seconds),
        )
        self._conn.commit()

    def stats(self, *, now: float | None = None) -> dict[str, int]:
        """Return count of active (non-expired) cache entries."""
        ts = time.time() if now is None else now
        self._prune(ts)
        count = int(self._conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0])
        return {"entries": count}
