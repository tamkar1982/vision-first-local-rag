"""Local 3-level Qdrant Vector Database (page + X-page block + document overview)."""

from __future__ import annotations

import uuid
from typing import Any, Literal

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from .config import Settings, settings


def _deterministic_point_id(level: str, doc_id: str, page_start: int, page_end: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"vision_rag://{level}/{doc_id}/{page_start}-{page_end}"))


class QdrantHierarchyStore:
    """
    Stores all 3 hierarchical memory levels in Qdrant (embedded local disk or Docker server):
      - level='page'     : individual PDF page (linked to std/hires PNG)
      - level='block'    : X-page context summary block (preserves multi-page context at low token cost)
      - level='document' : whole-document executive overview
    """

    def __init__(self, cfg: Settings | None = None, vector_dim: int = 768) -> None:
        self.cfg = cfg or settings
        self.collection_name = self.cfg.qdrant_collection
        self.vector_dim = vector_dim
        if self.cfg.qdrant_url.strip():
            self.client = QdrantClient(url=self.cfg.qdrant_url.strip(), timeout=30.0)
            self.backend_label = self.cfg.qdrant_url.strip()
        else:
            self.client = QdrantClient(path=str(self.cfg.qdrant_path))
            self.backend_label = f"local embedded ({self.cfg.qdrant_path})"
        self._ensure_collection(vector_dim)

    def _ensure_collection(self, dim: int) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        else:
            info = self.client.get_collection(self.collection_name)
            cur_size = info.config.params.vectors.size  # type: ignore[union-attr]
            if cur_size != dim:
                self.client.delete_collection(self.collection_name)
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )

    def upsert_points(self, items: list[tuple[str, np.ndarray, dict[str, Any]]]) -> int:
        if not items:
            return 0
        dim = int(items[0][1].shape[0])
        self._ensure_collection(dim)
        points = [
            PointStruct(id=pid, vector=vec.astype(float).tolist(), payload=payload)
            for pid, vec, payload in items
        ]
        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    def make_page_point(
        self,
        *,
        page_id: int,
        doc_id: str,
        filename: str,
        page_number: int,
        vector: np.ndarray,
        visual_density: str,
        cross_ref_pages: list[int],
        title: str,
        searchable_text: str,
    ) -> tuple[str, np.ndarray, dict[str, Any]]:
        pid = _deterministic_point_id("page", doc_id, page_number, page_number)
        payload = {
            "level": "page",
            "page_id": page_id,
            "doc_id": doc_id,
            "filename": filename,
            "page_start": page_number,
            "page_end": page_number,
            "page_number": page_number,
            "visual_density": visual_density,
            "cross_ref_pages": cross_ref_pages,
            "title": title,
            "text_preview": searchable_text[:1200],
        }
        return pid, vector, payload

    def make_block_point(
        self,
        *,
        block_index: int,
        doc_id: str,
        filename: str,
        page_start: int,
        page_end: int,
        title: str,
        searchable_text: str,
        vector: np.ndarray,
    ) -> tuple[str, np.ndarray, dict[str, Any]]:
        pid = _deterministic_point_id("block", doc_id, page_start, page_end)
        payload = {
            "level": "block",
            "block_index": block_index,
            "doc_id": doc_id,
            "filename": filename,
            "page_start": page_start,
            "page_end": page_end,
            "title": title,
            "text": searchable_text,
        }
        return pid, vector, payload

    def make_document_point(
        self,
        *,
        doc_id: str,
        filename: str,
        total_pages: int,
        title: str,
        searchable_text: str,
        vector: np.ndarray,
    ) -> tuple[str, np.ndarray, dict[str, Any]]:
        pid = _deterministic_point_id("document", doc_id, 1, total_pages)
        payload = {
            "level": "document",
            "doc_id": doc_id,
            "filename": filename,
            "page_start": 1,
            "page_end": total_pages,
            "title": title,
            "text": searchable_text,
        }
        return pid, vector, payload

    def delete_document_points(self, doc_id: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
            wait=True,
        )

    def search(
        self,
        query_vector: np.ndarray,
        *,
        level: Literal["page", "block", "document"] | None = None,
        doc_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        must: list[FieldCondition] = []
        if level:
            must.append(FieldCondition(key="level", match=MatchValue(value=level)))
        if doc_ids:
            must.append(FieldCondition(key="doc_id", match=MatchAny(any=doc_ids)))
        q_filter = Filter(must=must) if must else None

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.astype(float).tolist(),
            query_filter=q_filter,
            limit=limit,
            with_payload=True,
        )
        out: list[dict[str, Any]] = []
        for pt in response.points:
            payload = dict(pt.payload or {})
            payload["score"] = float(pt.score)
            payload["qdrant_id"] = str(pt.id)
            out.append(payload)
        return out

    def count_by_level(self, doc_id: str | None = None) -> dict[str, int]:
        counts: dict[str, int] = {}
        for lvl in ("page", "block", "document"):
            must = [FieldCondition(key="level", match=MatchValue(value=lvl))]
            if doc_id:
                must.append(FieldCondition(key="doc_id", match=MatchValue(value=doc_id)))
            res = self.client.count(
                collection_name=self.collection_name,
                count_filter=Filter(must=must),
                exact=True,
            )
            counts[lvl] = int(res.count)
        counts["total"] = sum(counts.values())
        return counts
