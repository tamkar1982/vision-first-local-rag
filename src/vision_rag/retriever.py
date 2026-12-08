"""3-Level Hierarchical Qdrant + BM25 Vision Retriever with Neighbor Windowing & Cross-Reference Expansion."""

from __future__ import annotations

import json
from typing import Any

from .config import Settings, settings
from .embeddings import LocalEmbedder
from .qdrant_store import QdrantHierarchyStore
from .schemas import ContextMemoryRef, SelectedPageRef
from .store import VisionRAGStore


class VisionRetriever:
    def __init__(
        self,
        store: VisionRAGStore | None = None,
        qdrant: QdrantHierarchyStore | None = None,
        embedder: LocalEmbedder | None = None,
        cfg: Settings | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self.store = store or VisionRAGStore(self.cfg.db_path)
        self.qdrant = qdrant or QdrantHierarchyStore(self.cfg)
        self.embedder = embedder or LocalEmbedder(self.cfg.embedding_model)

    def retrieve_hierarchical_memories(
        self,
        query: str,
        *,
        doc_ids: list[str] | None = None,
        top_blocks: int = 3,
        top_docs: int = 2,
    ) -> list[tuple[ContextMemoryRef, str]]:
        """
        Query Qdrant Level 3 (document overview) and Level 2 (X-page context blocks)
        so Qwen4-35B always has full macro context WITHOUT needing a 1M context window!
        """
        q_vec = self.embedder.embed_query(query)
        memories: list[tuple[ContextMemoryRef, str]] = []

        doc_hits = self.qdrant.search(q_vec, level="document", doc_ids=doc_ids, limit=top_docs)
        for h in doc_hits:
            ref = ContextMemoryRef(
                level="document",
                doc_id=h["doc_id"],
                filename=h["filename"],
                page_start=int(h["page_start"]),
                page_end=int(h["page_end"]),
                title=h.get("title", ""),
                score=round(float(h["score"]), 4),
            )
            memories.append((ref, h.get("text", "")))

        block_hits = self.qdrant.search(q_vec, level="block", doc_ids=doc_ids, limit=top_blocks)
        # Keep blocks in deterministic ascending page order for prefix cache friendliness
        block_hits.sort(key=lambda x: (x["doc_id"], int(x["page_start"])))
        for h in block_hits:
            ref = ContextMemoryRef(
                level="block",
                doc_id=h["doc_id"],
                filename=h["filename"],
                page_start=int(h["page_start"]),
                page_end=int(h["page_end"]),
                title=h.get("title", ""),
                score=round(float(h["score"]), 4),
            )
            memories.append((ref, h.get("text", "")))

        return memories

    def retrieve_hybrid_vision_pages(
        self,
        query: str,
        *,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        window_radius: int | None = None,
        expand_cross_refs: bool | None = None,
        max_total_pages: int | None = None,
        force_hires: bool = False,
    ) -> list[tuple[SelectedPageRef, dict[str, Any]]]:
        """
        1. Hybrid BM25 (SQLite FTS5) + Qdrant Dense Semantic Search (Level 1 pages) fused via RRF.
        2. Expands cross-references (e.g. 'siehe Seite 6') automatically.
        3. Expands window neighbors (p-1, p+1) within max_total_pages budget.
        4. Sorts deterministically by (doc_id, page_number) to maximize OMLX Prefix/KV-Cache hits!
        """
        k = top_k if top_k is not None else self.cfg.default_top_k
        w_rad = window_radius if window_radius is not None else self.cfg.default_window_radius
        max_pages = max_total_pages if max_total_pages is not None else self.cfg.max_vision_pages
        do_xref = (
            expand_cross_refs
            if expand_cross_refs is not None
            else self.cfg.enable_cross_ref_expansion
        )

        # 1. BM25 FTS5 Search (lexical precision for exact IDs, codes, metrics)
        fts_hits = self.store.search_pages_fts(query, doc_ids=doc_ids, limit=30)

        # 2. Qdrant Vector Search (Level 1 page vectors)
        q_vec = self.embedder.embed_query(query)
        qdrant_hits = self.qdrant.search(q_vec, level="page", doc_ids=doc_ids, limit=30)

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_k = 60.0
        rrf_scores: dict[int, float] = {}
        for rank, (pid, _) in enumerate(fts_hits):
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, hit in enumerate(qdrant_hits):
            pid = int(hit["page_id"])
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank + 1)

        if not rrf_scores:
            all_pages = self.store.get_pages_for_docs(doc_ids)[: min(k, max_pages)]
            return self._pack_ordered(
                [(p, "fallback", 0.0) for p in all_pages], force_hires=force_hires
            )

        seed_limit = min(k, max_pages)
        top_ids = sorted(rrf_scores.keys(), key=lambda pid: rrf_scores[pid], reverse=True)[:seed_limit]
        seed_map = self.store.get_pages_by_ids(top_ids)

        chosen: dict[tuple[str, int], tuple[dict[str, Any], str, float]] = {}
        for pid in top_ids:
            if pid not in seed_map:
                continue
            p = seed_map[pid]
            chosen[(p["doc_id"], int(p["page_number"]))] = (p, "qdrant_hybrid", round(rrf_scores[pid], 5))

        involved_docs = sorted({p["doc_id"] for p in seed_map.values()})
        page_offsets = self.store.get_printed_page_offsets(involved_docs)
        doc_pages_lookup: dict[tuple[str, int], dict[str, Any]] = {
            (p["doc_id"], int(p["page_number"])): p
            for p in self.store.get_pages_for_docs(involved_docs)
        }

        # 4. Cross-Reference Expansion (applies printed_page_offset so 'see p.21' maps to PDF p.34!)
        if do_xref:
            for pid in top_ids:
                if pid not in seed_map:
                    continue
                p = seed_map[pid]
                offset = page_offsets.get(p["doc_id"], 0)
                try:
                    refs = json.loads(p.get("cross_ref_pages_json") or "[]")
                except json.JSONDecodeError:
                    refs = []
                for ref_page in refs:
                    mapped_page = int(ref_page) + offset if offset > 0 else int(ref_page)
                    key = (p["doc_id"], mapped_page)
                    if key not in doc_pages_lookup and offset > 0:
                        key = (p["doc_id"], int(ref_page))
                    if key not in chosen and key in doc_pages_lookup and len(chosen) < max_pages:
                        chosen[key] = (doc_pages_lookup[key], "cross_reference", 0.0)

        # 5. Neighbor Window Expansion (p-1, p+1)
        if w_rad > 0:
            for pid in top_ids:
                if pid not in seed_map:
                    continue
                p = seed_map[pid]
                pnum = int(p["page_number"])
                for delta in range(-w_rad, w_rad + 1):
                    if delta == 0:
                        continue
                    key = (p["doc_id"], pnum + delta)
                    if key not in chosen and key in doc_pages_lookup and len(chosen) < max_pages:
                        chosen[key] = (doc_pages_lookup[key], "window_neighbor", 0.0)

        # 6. Deterministic ascending order -> maximizes OMLX KV-cache prefix reuse
        ordered = [chosen[k] for k in sorted(chosen.keys())]
        return self._pack_ordered(ordered, force_hires=force_hires)

    def retrieve_full_document_pages(
        self,
        doc_ids: list[str] | None = None,
        *,
        max_model_len: int = 262144,
        force_hires: bool = False,
    ) -> tuple[list[tuple[SelectedPageRef, dict[str, Any]]], dict[str, Any]]:
        """Load ALL pages of the selected document(s) in deterministic order within token budget."""
        pages = self.store.get_pages_for_docs(doc_ids)
        budget = max_model_len - self.cfg.reserved_output_tokens - 4096
        est_total = 0
        included: list[tuple[dict[str, Any], str, float]] = []
        truncated = False

        for p in pages:
            use_hires = force_hires or (p.get("visual_density") == "high")
            est_cost = (
                self.cfg.est_tokens_per_hires_page if use_hires else self.cfg.est_tokens_per_std_page
            )
            if est_total + est_cost > budget and use_hires and not force_hires:
                est_cost = self.cfg.est_tokens_per_std_page
            if est_total + est_cost > budget:
                truncated = True
                break
            est_total += est_cost
            included.append((p, "full_document", 1.0))

        budget_info = {
            "max_model_len": max_model_len,
            "available_context_budget": budget,
            "estimated_prompt_tokens": est_total,
            "total_corpus_pages": len(pages),
            "loaded_pages": len(included),
            "truncated": truncated,
        }
        return self._pack_ordered(included, force_hires=force_hires), budget_info

    def retrieve_text_chunks_baseline(
        self,
        query: str,
        *,
        doc_ids: list[str] | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        q_vec = self.embedder.embed_query(query)
        return self.store.search_text_chunks(query, q_vec, doc_ids=doc_ids, top_k=top_k)

    @staticmethod
    def _pack_ordered(
        items: list[tuple[dict[str, Any], str, float]],
        *,
        force_hires: bool = False,
    ) -> list[tuple[SelectedPageRef, dict[str, Any]]]:
        result: list[tuple[SelectedPageRef, dict[str, Any]]] = []
        for p, reason, score in items:
            use_hires = force_hires or (p.get("visual_density") == "high")
            res_label = "hires" if use_hires else "std"
            img_path = p["hires_image_path"] if use_hires else p["std_image_path"]
            ref = SelectedPageRef(
                doc_id=p["doc_id"],
                filename=p["filename"],
                page_number=int(p["page_number"]),
                reason=reason,
                score=score,
                resolution=res_label,
                image_path=img_path,
            )
            result.append((ref, p))
        return result
