"""Persistent local SQLite store with FTS5 (BM25), dense embeddings, and audit logs."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import settings
from .embeddings import LocalEmbedder
from .schemas import BlockSummary, DocumentSummary, PageExtraction, QueryResult


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    source_path TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    total_pages INTEGER NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    ingested_at TEXT NOT NULL,
    extraction_model TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'in_progress',
    audit_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    std_image_path TEXT NOT NULL,
    hires_image_path TEXT NOT NULL,
    width_px INTEGER NOT NULL,
    height_px INTEGER NOT NULL,
    native_text TEXT NOT NULL DEFAULT '',
    extraction_json TEXT NOT NULL DEFAULT '{}',
    searchable_text TEXT NOT NULL DEFAULT '',
    visual_density TEXT NOT NULL DEFAULT 'medium',
    cross_ref_pages_json TEXT NOT NULL DEFAULT '[]',
    extraction_tokens INTEGER NOT NULL DEFAULT 0,
    extraction_time_s REAL NOT NULL DEFAULT 0.0,
    extraction_ok INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL DEFAULT '',
    UNIQUE(doc_id, page_number)
);

CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
    page_id UNINDEXED,
    doc_id UNINDEXED,
    page_number UNINDEXED,
    content,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS page_embeddings (
    page_id INTEGER PRIMARY KEY REFERENCES pages(id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    dim INTEGER NOT NULL,
    embedding_blob BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS text_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding_blob BLOB,
    UNIQUE(doc_id, page_number, chunk_index)
);

CREATE VIRTUAL TABLE IF NOT EXISTS text_chunks_fts USING fts5(
    chunk_id UNINDEXED,
    doc_id UNINDEXED,
    page_number UNINDEXED,
    content,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS context_blocks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    block_index INTEGER NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    block_title TEXT NOT NULL DEFAULT '',
    summary_json TEXT NOT NULL DEFAULT '{}',
    searchable_text TEXT NOT NULL DEFAULT '',
    tokens_used INTEGER NOT NULL DEFAULT 0,
    UNIQUE(doc_id, page_start, page_end)
);

CREATE TABLE IF NOT EXISTS document_summaries (
    doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
    document_title TEXT NOT NULL DEFAULT '',
    summary_json TEXT NOT NULL DEFAULT '{}',
    searchable_text TEXT NOT NULL DEFAULT '',
    tokens_used INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS query_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    mode TEXT NOT NULL,
    question TEXT NOT NULL,
    doc_ids_json TEXT NOT NULL,
    selected_pages_json TEXT NOT NULL,
    answer TEXT NOT NULL,
    telemetry_json TEXT NOT NULL,
    verification_json TEXT NOT NULL
);
"""


def _sanitize_fts_query(query: str) -> str:
    """Turn arbitrary German/English user text into a safe FTS5 OR query."""
    tokens = re.findall(r"[A-Za-z0-9ÄÖÜäöüß]+", query)
    clean = [t for t in tokens if len(t) >= 2]
    if not clean:
        return '""'
    return " OR ".join(f'"{t}"' for t in clean[:24])


class VisionRAGStore:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe live migration for existing DBs: add printed_page_offset if missing
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
            if "printed_page_offset" not in cols:
                conn.execute("ALTER TABLE documents ADD COLUMN printed_page_offset INTEGER NOT NULL DEFAULT 0")

    # ---------- Documents ----------

    def get_document_by_sha256(self, sha256: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
            return dict(row) if row else None

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*,
                       COUNT(DISTINCT p.id) AS stored_pages,
                       SUM(CASE WHEN p.extraction_ok = 1 THEN 1 ELSE 0 END) AS extracted_pages,
                       (SELECT COUNT(*) FROM context_blocks cb WHERE cb.doc_id = d.doc_id) AS block_count
                FROM documents d
                LEFT JOIN pages p ON p.doc_id = d.doc_id
                GROUP BY d.doc_id
                ORDER BY d.ingested_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_document(
        self,
        *,
        doc_id: str,
        filename: str,
        source_path: str,
        sha256: str,
        total_pages: int,
        file_size_bytes: int,
        extraction_model: str,
        status: str = "in_progress",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, source_path, sha256, total_pages,
                    file_size_bytes, ingested_at, extraction_model, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename=excluded.filename,
                    source_path=excluded.source_path,
                    total_pages=excluded.total_pages,
                    file_size_bytes=excluded.file_size_bytes,
                    ingested_at=excluded.ingested_at,
                    extraction_model=excluded.extraction_model,
                    status=excluded.status
                """,
                (doc_id, filename, source_path, sha256, total_pages, file_size_bytes, now, extraction_model, status),
            )

    def finalize_document_audit(
        self,
        doc_id: str,
        audit: dict[str, Any],
        status: str,
        printed_page_offset: int | None = None,
    ) -> None:
        with self._connect() as conn:
            if printed_page_offset is not None:
                conn.execute(
                    "UPDATE documents SET status = ?, audit_json = ?, printed_page_offset = ? WHERE doc_id = ?",
                    (status, json.dumps(audit, ensure_ascii=False), int(printed_page_offset), doc_id),
                )
            else:
                conn.execute(
                    "UPDATE documents SET status = ?, audit_json = ? WHERE doc_id = ?",
                    (status, json.dumps(audit, ensure_ascii=False), doc_id),
                )

    def set_printed_page_offset(self, doc_id: str, offset: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET printed_page_offset = ? WHERE doc_id = ?",
                (int(offset), doc_id),
            )

    def get_printed_page_offsets(self, doc_ids: list[str] | None = None) -> dict[str, int]:
        with self._connect() as conn:
            if doc_ids:
                ph = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"SELECT doc_id, printed_page_offset FROM documents WHERE doc_id IN ({ph})",
                    doc_ids,
                ).fetchall()
            else:
                rows = conn.execute("SELECT doc_id, printed_page_offset FROM documents").fetchall()
            return {r["doc_id"]: int(r["printed_page_offset"] or 0) for r in rows}

    # ---------- Pages ----------

    def get_page(self, doc_id: str, page_number: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT p.*, d.filename
                FROM pages p
                JOIN documents d ON d.doc_id = p.doc_id
                WHERE p.doc_id = ? AND p.page_number = ?
                """,
                (doc_id, page_number),
            ).fetchone()
            return dict(row) if row else None

    def get_pages_for_docs(self, doc_ids: list[str] | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"""
                    SELECT p.*, d.filename
                    FROM pages p
                    JOIN documents d ON d.doc_id = p.doc_id
                    WHERE p.doc_id IN ({placeholders})
                    ORDER BY p.doc_id ASC, p.page_number ASC
                    """,
                    doc_ids,
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT p.*, d.filename
                    FROM pages p
                    JOIN documents d ON d.doc_id = p.doc_id
                    ORDER BY p.doc_id ASC, p.page_number ASC
                    """
                ).fetchall()
            return [dict(r) for r in rows]

    def upsert_page(
        self,
        *,
        doc_id: str,
        page_number: int,
        std_image_path: str,
        hires_image_path: str,
        width_px: int,
        height_px: int,
        native_text: str,
        extraction: PageExtraction | None,
        extraction_tokens: int,
        extraction_time_s: float,
        extraction_ok: bool,
        error_message: str = "",
    ) -> int:
        extraction_json = extraction.model_dump_json() if extraction else "{}"
        searchable_text = extraction.to_searchable_text(native_text) if extraction else native_text
        visual_density = extraction.visual_density if extraction else "medium"
        cross_refs = (
            sorted({c.target_page for c in extraction.cross_references if c.target_page is not None})
            if extraction
            else []
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pages (
                    doc_id, page_number, std_image_path, hires_image_path,
                    width_px, height_px, native_text, extraction_json,
                    searchable_text, visual_density, cross_ref_pages_json,
                    extraction_tokens, extraction_time_s, extraction_ok, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id, page_number) DO UPDATE SET
                    std_image_path=excluded.std_image_path,
                    hires_image_path=excluded.hires_image_path,
                    width_px=excluded.width_px,
                    height_px=excluded.height_px,
                    native_text=excluded.native_text,
                    extraction_json=excluded.extraction_json,
                    searchable_text=excluded.searchable_text,
                    visual_density=excluded.visual_density,
                    cross_ref_pages_json=excluded.cross_ref_pages_json,
                    extraction_tokens=excluded.extraction_tokens,
                    extraction_time_s=excluded.extraction_time_s,
                    extraction_ok=excluded.extraction_ok,
                    error_message=excluded.error_message
                """,
                (
                    doc_id,
                    page_number,
                    std_image_path,
                    hires_image_path,
                    width_px,
                    height_px,
                    native_text,
                    extraction_json,
                    searchable_text,
                    visual_density,
                    json.dumps(cross_refs),
                    extraction_tokens,
                    extraction_time_s,
                    1 if extraction_ok else 0,
                    error_message,
                ),
            )
            page_id = int(
                conn.execute(
                    "SELECT id FROM pages WHERE doc_id = ? AND page_number = ?",
                    (doc_id, page_number),
                ).fetchone()["id"]
            )
            # Keep FTS5 in sync
            conn.execute("DELETE FROM pages_fts WHERE page_id = ?", (page_id,))
            conn.execute(
                "INSERT INTO pages_fts (page_id, doc_id, page_number, content) VALUES (?, ?, ?, ?)",
                (page_id, doc_id, page_number, searchable_text),
            )
            return page_id

    def upsert_page_embedding(self, page_id: int, model_name: str, vector: np.ndarray) -> None:
        blob = LocalEmbedder.serialize(vector)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO page_embeddings (page_id, model_name, dim, embedding_blob)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(page_id) DO UPDATE SET
                    model_name=excluded.model_name,
                    dim=excluded.dim,
                    embedding_blob=excluded.embedding_blob
                """,
                (page_id, model_name, int(vector.shape[0]), blob),
            )

    def search_pages_fts(self, query: str, doc_ids: list[str] | None = None, limit: int = 20) -> list[tuple[int, float]]:
        fts_q = _sanitize_fts_query(query)
        with self._connect() as conn:
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"""
                    SELECT page_id, bm25(pages_fts) AS rank
                    FROM pages_fts
                    WHERE pages_fts MATCH ? AND doc_id IN ({placeholders})
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    [fts_q, *doc_ids, limit],
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT page_id, bm25(pages_fts) AS rank
                    FROM pages_fts
                    WHERE pages_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (fts_q, limit),
                ).fetchall()
            return [(int(r["page_id"]), float(-r["rank"])) for r in rows]

    def load_page_embeddings(self, doc_ids: list[str] | None = None) -> tuple[list[int], np.ndarray]:
        with self._connect() as conn:
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"""
                    SELECT pe.page_id, pe.embedding_blob
                    FROM page_embeddings pe
                    JOIN pages p ON p.id = pe.page_id
                    WHERE p.doc_id IN ({placeholders})
                    ORDER BY pe.page_id ASC
                    """,
                    doc_ids,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT page_id, embedding_blob FROM page_embeddings ORDER BY page_id ASC"
                ).fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)
        ids = [int(r["page_id"]) for r in rows]
        mat = np.vstack([LocalEmbedder.deserialize(r["embedding_blob"]) for r in rows])
        return ids, mat

    def get_pages_by_ids(self, page_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not page_ids:
            return {}
        placeholders = ",".join("?" for _ in page_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT p.*, d.filename
                FROM pages p
                JOIN documents d ON d.doc_id = p.doc_id
                WHERE p.id IN ({placeholders})
                """,
                page_ids,
            ).fetchall()
            return {int(r["id"]): dict(r) for r in rows}

    # ---------- Text Chunk Baseline ----------

    def replace_text_chunks_for_doc(
        self,
        doc_id: str,
        chunks: list[tuple[int, int, str, np.ndarray | None]],
    ) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM text_chunks_fts WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM text_chunks WHERE doc_id = ?", (doc_id,))
            for page_number, chunk_idx, text, vec in chunks:
                blob = LocalEmbedder.serialize(vec) if vec is not None else None
                cur = conn.execute(
                    """
                    INSERT INTO text_chunks (doc_id, page_number, chunk_index, chunk_text, embedding_blob)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (doc_id, page_number, chunk_idx, text, blob),
                )
                chunk_id = int(cur.lastrowid)
                conn.execute(
                    "INSERT INTO text_chunks_fts (chunk_id, doc_id, page_number, content) VALUES (?, ?, ?, ?)",
                    (chunk_id, doc_id, page_number, text),
                )

    def search_text_chunks(
        self,
        query: str,
        query_vec: np.ndarray,
        doc_ids: list[str] | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        fts_q = _sanitize_fts_query(query)
        with self._connect() as conn:
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                fts_rows = conn.execute(
                    f"""
                    SELECT chunk_id, bm25(text_chunks_fts) AS rank
                    FROM text_chunks_fts
                    WHERE text_chunks_fts MATCH ? AND doc_id IN ({placeholders})
                    ORDER BY rank ASC
                    LIMIT 25
                    """,
                    [fts_q, *doc_ids],
                ).fetchall()
                all_chunks = conn.execute(
                    f"""
                    SELECT tc.*, d.filename
                    FROM text_chunks tc
                    JOIN documents d ON d.doc_id = tc.doc_id
                    WHERE tc.doc_id IN ({placeholders})
                    """,
                    doc_ids,
                ).fetchall()
            else:
                fts_rows = conn.execute(
                    """
                    SELECT chunk_id, bm25(text_chunks_fts) AS rank
                    FROM text_chunks_fts
                    WHERE text_chunks_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT 25
                    """,
                    (fts_q,),
                ).fetchall()
                all_chunks = conn.execute(
                    """
                    SELECT tc.*, d.filename
                    FROM text_chunks tc
                    JOIN documents d ON d.doc_id = tc.doc_id
                    """
                ).fetchall()

        if not all_chunks:
            return []

        chunk_map = {int(r["id"]): dict(r) for r in all_chunks}
        scores: dict[int, float] = {}
        k_rrf = 60.0

        for rank_idx, row in enumerate(fts_rows):
            cid = int(row["chunk_id"])
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k_rrf + rank_idx + 1)

        vec_ids = [cid for cid, c in chunk_map.items() if c["embedding_blob"] is not None]
        if vec_ids and query_vec.size > 0:
            mat = np.vstack([LocalEmbedder.deserialize(chunk_map[cid]["embedding_blob"]) for cid in vec_ids])
            sims = mat @ query_vec
            order = np.argsort(-sims)[:25]
            for rank_idx, idx in enumerate(order):
                cid = vec_ids[int(idx)]
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (k_rrf + rank_idx + 1)

        ranked_ids = sorted(scores.keys(), key=lambda c: scores[c], reverse=True)[:top_k]
        out: list[dict[str, Any]] = []
        for cid in ranked_ids:
            item = dict(chunk_map[cid])
            item.pop("embedding_blob", None)
            item["score"] = round(scores[cid], 5)
            out.append(item)
        return out

    # ---------- Hierarchical Context Blocks & Document Summaries ----------

    def replace_context_blocks(
        self,
        doc_id: str,
        blocks: list[tuple[int, BlockSummary, int]],
    ) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM context_blocks WHERE doc_id = ?", (doc_id,))
            for block_idx, summary, tokens in blocks:
                conn.execute(
                    """
                    INSERT INTO context_blocks (
                        doc_id, block_index, page_start, page_end,
                        block_title, summary_json, searchable_text, tokens_used
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        block_idx,
                        summary.page_start,
                        summary.page_end,
                        summary.block_title,
                        summary.model_dump_json(),
                        summary.to_searchable_text(),
                        tokens,
                    ),
                )

    def get_context_blocks(self, doc_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM context_blocks WHERE doc_id = ? ORDER BY page_start ASC",
                (doc_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_document_summary(self, doc_id: str, summary: DocumentSummary, tokens: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO document_summaries (doc_id, document_title, summary_json, searchable_text, tokens_used)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    document_title=excluded.document_title,
                    summary_json=excluded.summary_json,
                    searchable_text=excluded.searchable_text,
                    tokens_used=excluded.tokens_used
                """,
                (doc_id, summary.document_title, summary.model_dump_json(), summary.to_searchable_text(), tokens),
            )

    def get_document_summary(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM document_summaries WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return dict(row) if row else None

    # ---------- Telemetry / Query Logs ----------

    def log_query(self, result: QueryResult, doc_ids: list[str] | None = None) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO query_logs (
                    created_at, mode, question, doc_ids_json,
                    selected_pages_json, answer, telemetry_json, verification_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    result.mode,
                    result.question,
                    json.dumps(doc_ids or []),
                    json.dumps([p.model_dump() for p in result.selected_pages], ensure_ascii=False),
                    result.answer,
                    result.telemetry.model_dump_json(),
                    result.verification.model_dump_json(),
                ),
            )
            return int(cur.lastrowid)

    def get_recent_query_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
