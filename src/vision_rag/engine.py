"""Core 3-Level Hierarchical Qdrant Vision-RAG Engine + Streaming + Append-Only Hybrid KV-Cache Chat."""

from __future__ import annotations

from typing import Any, Callable, Literal

from .config import Settings, settings
from .embeddings import LocalEmbedder
from .omlx_client import OMLXClient
from .qdrant_store import QdrantHierarchyStore
from .retriever import VisionRetriever
from .schemas import ContextMemoryRef, QueryResult, SelectedPageRef
from .store import VisionRAGStore
from .verifier import verify_answer


VISION_SYSTEM_PROMPT = (
    "Du bist ein praeziser, faktenbasierter Engineering- & Dokumenten-Assistent. "
    "Du erhaeltst (a) kompakte hierarchische Kontextbloecke aus Qdrant (Dokument-Ueberblick & X-Seiten-Bloecke) "
    "fuer den Gesamtueberblick sowie (b) die wichtigsten PDF-Seiten direkt als hochaufloesende Bilder.\n"
    "STRIKTE REGELN:\n"
    "1. Stuetze dich AUSSCHLIESSLICH auf die bereitgestellten Seitenbilder (inkl. Diagramme, "
    "Tabellen, Farbcodierungen, Fussnoten, Stempel und Kennlinien) sowie die Qdrant-Kontextbloecke.\n"
    "2. Bei visuellen Details (Diagramme, Ampel-Farben, exakte Zahlen) haben die echten Seitenbilder immer Vorrang.\n"
    "3. Belege JEDE wichtige Aussage, Zahl und Einschraenkung mit exakter Quellenangabe im Format "
    "[Dateiname, S. X].\n"
    "4. Uebersehe niemals Kleingedrucktes, Fussnoten, Warnboxen oder Ausnahmen.\n"
    "5. Wenn eine Information nicht in den Quellen enthalten ist, sage das klar und rate nicht.\n"
    "6. Antworte klar, strukturiert und in der Sprache der Nutzerfrage."
)

TEXT_BASELINE_SYSTEM_PROMPT = (
    "Du bist ein faktenbasierter Dokumenten-Assistent (Text-Only RAG Baseline). "
    "Nutze AUSSCHLIESSLICH die bereitgestellten Text-Chunks. "
    "Belege Aussagen mit [Dateiname, S. X]. "
    "Wenn eine Information (z. B. aus einer Grafik oder Farbcodierung) nicht in den Text-Chunks steht, "
    "sage ehrlich, dass sie nicht in den Textdaten enthalten ist."
)


def _build_vision_document_prefix(
    selected: list[tuple[SelectedPageRef, dict[str, Any]]],
    client: OMLXClient,
    *,
    cfg: Settings | None = None,
    memories: list[tuple[ContextMemoryRef, str]] | None = None,
    include_text_anchor: bool = True,
    header_label: str = "VISUELLE PRIMAERQUELLEN (Ausgewaehlte PDF-Seiten als echte Bilder)",
) -> list[dict[str, Any]]:
    """
    Build a deterministic, cache-friendly multimodal content array:
    1. Compact Qdrant hierarchical memory (Document Overview + X-Page Context Blocks)
    2. Targeted PDF pages in ascending order as sweet-spot-sized images (1280px std / 2048px hires)
    """
    c = cfg or settings
    content: list[dict[str, Any]] = []

    if memories:
        mem_parts = [
            "=== HIERARCHISCHES QDRANT-KONTEXTGEDAECHTNIS (Gesamtueberblick & X-Seiten-Bloecke) ==="
        ]
        for ref, txt in memories:
            tag = "DOKUMENT-UEBERSICHT" if ref.level == "document" else f"KONTEXTBLOCK S. {ref.page_start}-{ref.page_end}"
            mem_parts.append(f"\n[{tag} | {ref.filename}]\n{txt}")
        content.append({"type": "text", "text": "\n".join(mem_parts)})

    if selected:
        content.append(
            {
                "type": "text",
                "text": (
                    f"\n=== {header_label} ===\n"
                    "Lies Diagramme, Farbcodierungen, Tabellen und Fussnoten direkt aus den Bildern:"
                ),
            }
        )

    for ref, row in selected:
        max_dim = c.vision_hires_max_dim if ref.resolution == "hires" else c.vision_std_max_dim
        header = (
            f"\n--- DOKUMENT: {ref.filename} | SEITE {ref.page_number} "
            f"(Aufloesung: {ref.resolution}, Auswahl: {ref.reason}) ---"
        )
        if include_text_anchor and (row.get("native_text") or "").strip():
            anchor = row["native_text"].strip()[:1800]
            header += f"\n[Nativer Text-Anker S. {ref.page_number}]:\n{anchor}"
        content.append({"type": "text", "text": header})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": client.encode_image_data_url(
                        ref.image_path, max_dim=max_dim, jpeg_quality=c.vision_jpeg_quality
                    )
                },
            }
        )
    return content


class VisionRAGEngine:
    def __init__(
        self,
        store: VisionRAGStore | None = None,
        qdrant: QdrantHierarchyStore | None = None,
        client: OMLXClient | None = None,
        embedder: LocalEmbedder | None = None,
        cfg: Settings | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self.store = store or VisionRAGStore(self.cfg.db_path)
        self.qdrant = qdrant or QdrantHierarchyStore(self.cfg)
        self.client = client or OMLXClient(self.cfg)
        self.embedder = embedder or LocalEmbedder(self.cfg.embedding_model)
        self.retriever = VisionRetriever(self.store, self.qdrant, self.embedder, self.cfg)

    def _run_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 12288,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ):
        if stream or on_token is not None or on_reasoning is not None:
            return self.client.stream_chat_completion(
                messages,
                temperature=0.0,
                max_tokens=max_tokens,
                on_token=on_token,
                on_reasoning=on_reasoning,
            )
        return self.client.chat_completion(messages, temperature=0.0, max_tokens=max_tokens)

    def ask(
        self,
        question: str,
        *,
        mode: Literal["hybrid_vision", "full_vision", "text_chunk_baseline"] = "hybrid_vision",
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        window_radius: int | None = None,
        max_vision_pages: int | None = None,
        force_hires: bool = False,
        include_text_anchor: bool = True,
        log_to_db: bool = True,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> QueryResult:
        if mode == "text_chunk_baseline":
            return self._ask_text_baseline(
                question,
                doc_ids=doc_ids,
                top_k=top_k or 6,
                log_to_db=log_to_db,
                stream=stream,
                on_token=on_token,
                on_reasoning=on_reasoning,
            )

        memories: list[tuple[ContextMemoryRef, str]] = []
        if mode == "full_vision":
            model_info = self.client.get_active_model_info()
            max_len = int(model_info.get("max_model_len") or 262144)
            selected, _budget = self.retriever.retrieve_full_document_pages(
                doc_ids=doc_ids, max_model_len=max_len, force_hires=force_hires
            )
        else:
            memories = self.retriever.retrieve_hierarchical_memories(
                question, doc_ids=doc_ids, top_blocks=3, top_docs=2
            )
            selected = self.retriever.retrieve_hybrid_vision_pages(
                question,
                doc_ids=doc_ids,
                top_k=top_k,
                window_radius=window_radius,
                max_total_pages=max_vision_pages,
                force_hires=force_hires,
            )

        if not selected:
            raise RuntimeError("Keine indizierten Seiten gefunden. Bitte zuerst PDFs mit 'ingest' einlesen.")

        doc_prefix = _build_vision_document_prefix(
            selected, self.client, cfg=self.cfg, memories=memories, include_text_anchor=include_text_anchor
        )
        user_content = list(doc_prefix) + [
            {"type": "text", "text": f"\n\nNUTZERFRAGE:\n{question}"}
        ]
        messages = [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        answer, reasoning, telemetry = self._run_completion(
            messages, max_tokens=12288, stream=stream, on_token=on_token, on_reasoning=on_reasoning
        )

        refs = [r for r, _ in selected]
        rows = [row for _, row in selected]
        mem_refs = [m for m, _ in memories]
        mem_texts = [t for _, t in memories]
        verification = verify_answer(
            answer, refs, rows, context_memories=mem_refs, memory_texts=mem_texts
        )

        result = QueryResult(
            mode=mode,
            question=question,
            answer=answer,
            reasoning_content=reasoning,
            selected_pages=refs,
            context_memories=mem_refs,
            telemetry=telemetry,
            verification=verification,
        )
        if log_to_db:
            self.store.log_query(result, doc_ids=doc_ids)
        return result

    def _ask_text_baseline(
        self,
        question: str,
        *,
        doc_ids: list[str] | None,
        top_k: int,
        log_to_db: bool,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> QueryResult:
        chunks = self.retriever.retrieve_text_chunks_baseline(
            question, doc_ids=doc_ids, top_k=top_k
        )
        if not chunks:
            raise RuntimeError("Keine Text-Chunks gefunden. Bitte zuerst PDFs einlesen.")

        ctx_parts = []
        refs: list[SelectedPageRef] = []
        seen_pages: set[tuple[str, int]] = set()
        pseudo_rows: list[dict[str, Any]] = []

        for idx, ch in enumerate(chunks, 1):
            ctx_parts.append(
                f"[Chunk {idx} | {ch['filename']}, S. {ch['page_number']} | Score: {ch['score']}]\n"
                f"{ch['chunk_text']}"
            )
            key = (ch["doc_id"], int(ch["page_number"]))
            if key not in seen_pages:
                seen_pages.add(key)
                refs.append(
                    SelectedPageRef(
                        doc_id=ch["doc_id"],
                        filename=ch["filename"],
                        page_number=int(ch["page_number"]),
                        reason="text_chunk",
                        score=float(ch["score"]),
                        resolution="std",
                        image_path="",
                    )
                )
            pseudo_rows.append({"native_text": ch["chunk_text"], "searchable_text": ch["chunk_text"]})

        messages = [
            {"role": "system", "content": TEXT_BASELINE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "KONTEXT-CHUNKS:\n\n"
                    + "\n\n---\n\n".join(ctx_parts)
                    + f"\n\nNUTZERFRAGE:\n{question}"
                ),
            },
        ]
        answer, reasoning, telemetry = self._run_completion(
            messages, max_tokens=4096, stream=stream, on_token=on_token, on_reasoning=on_reasoning
        )
        verification = verify_answer(answer, refs, pseudo_rows)
        result = QueryResult(
            mode="text_chunk_baseline",
            question=question,
            answer=answer,
            reasoning_content=reasoning,
            selected_pages=refs,
            telemetry=telemetry,
            verification=verification,
        )
        if log_to_db:
            self.store.log_query(result, doc_ids=doc_ids)
        return result


class HybridVisionChatSession:
    """
    Append-Only KV-Cache Hybrid Chat Session for 100-10,000+ page libraries!
    - Turn 1 loads Qdrant Document Overview + top X-page blocks + top page images.
    - Follow-up turns check Qdrant:
        * Same topic -> 0 new images -> ~95-98% OMLX KV-Cache Hit (<1s TTFT!)
        * New topic  -> appends ONLY newly needed blocks/pages at the tail so the entire
                        prior conversation & page images stay untouched in OMLX KV-Cache!
    """

    def __init__(
        self,
        engine: VisionRAGEngine,
        *,
        doc_ids: list[str] | None = None,
        top_k: int = 4,
        window_radius: int = 1,
        max_vision_pages: int = 5,
        max_new_pages_per_turn: int = 3,
        force_hires: bool = False,
        include_text_anchor: bool = True,
    ) -> None:
        self.engine = engine
        self.doc_ids = doc_ids
        self.top_k = top_k
        self.window_radius = window_radius
        self.max_vision_pages = max_vision_pages
        self.max_new_pages_per_turn = max_new_pages_per_turn
        self.force_hires = force_hires
        self.include_text_anchor = include_text_anchor

        self.messages: list[dict[str, Any]] = [{"role": "system", "content": VISION_SYSTEM_PROMPT}]
        self._loaded_page_keys: set[tuple[str, int]] = set()
        self._loaded_mem_keys: set[tuple[str, str, int, int]] = set()
        self._all_refs: list[SelectedPageRef] = []
        self._all_rows: list[dict[str, Any]] = []
        self._all_mem_refs: list[ContextMemoryRef] = []
        self._all_mem_texts: list[str] = []

    def ask(
        self,
        question: str,
        *,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> QueryResult:
        is_first_turn = len(self.messages) == 1

        # Retrieve hierarchical Qdrant blocks + targeted pages for this turn
        cand_memories = self.engine.retriever.retrieve_hierarchical_memories(
            question, doc_ids=self.doc_ids, top_blocks=3, top_docs=2
        )
        cand_pages = self.engine.retriever.retrieve_hybrid_vision_pages(
            question,
            doc_ids=self.doc_ids,
            top_k=self.top_k,
            window_radius=self.window_radius,
            max_total_pages=self.max_vision_pages,
            force_hires=self.force_hires,
        )

        # Deduplicate against everything already pinned in OMLX KV-Cache!
        new_memories: list[tuple[ContextMemoryRef, str]] = []
        for mref, mtxt in cand_memories:
            mkey = (mref.level, mref.doc_id, mref.page_start, mref.page_end)
            if mkey not in self._loaded_mem_keys:
                self._loaded_mem_keys.add(mkey)
                new_memories.append((mref, mtxt))
                self._all_mem_refs.append(mref)
                self._all_mem_texts.append(mtxt)

        page_cap = self.max_vision_pages if is_first_turn else self.max_new_pages_per_turn
        new_pages: list[tuple[SelectedPageRef, dict[str, Any]]] = []
        for pref, prow in cand_pages:
            pkey = (pref.doc_id, pref.page_number)
            if pkey not in self._loaded_page_keys and len(new_pages) < page_cap:
                self._loaded_page_keys.add(pkey)
                new_pages.append((pref, prow))
                self._all_refs.append(pref)
                self._all_rows.append(prow)

        if not new_memories and not new_pages:
            # Pure KV-cache follow-up turn: zero redundant image/block tokens!
            self.messages.append({"role": "user", "content": question})
        else:
            label = (
                "VISUELLE PRIMAERQUELLEN (Ausgewaehlte PDF-Seiten als echte Bilder)"
                if is_first_turn
                else "NEU NACHGELADENE PDF-SEITEN FUER DIESE FOLGEFRAGE"
            )
            delta_prefix = _build_vision_document_prefix(
                new_pages,
                self.engine.client,
                cfg=self.engine.cfg,
                memories=new_memories,
                include_text_anchor=self.include_text_anchor,
                header_label=label,
            )
            user_content = list(delta_prefix) + [
                {"type": "text", "text": f"\n\nNUTZERFRAGE:\n{question}"}
            ]
            self.messages.append({"role": "user", "content": user_content})

        answer, reasoning, telemetry = self.engine._run_completion(
            self.messages, max_tokens=12288, stream=stream, on_token=on_token, on_reasoning=on_reasoning
        )
        self.messages.append({"role": "assistant", "content": answer})

        verification = verify_answer(
            answer,
            self._all_refs,
            self._all_rows,
            context_memories=self._all_mem_refs,
            memory_texts=self._all_mem_texts,
        )

        # Report pages relevant to this turn (newly loaded first, or candidate hits already cached)
        turn_refs = [r for r, _ in new_pages] if new_pages else [r for r, _ in cand_pages]
        result = QueryResult(
            mode="hybrid_vision",
            question=question,
            answer=answer,
            reasoning_content=reasoning,
            selected_pages=turn_refs,
            context_memories=list(self._all_mem_refs),
            telemetry=telemetry,
            verification=verification,
        )
        self.engine.store.log_query(result, doc_ids=self.doc_ids)
        return result


class VisionChatSession:
    """
    Full-document multi-turn chat session that keeps ALL loaded PDF page images pinned in the
    EXACT same initial message prefix so OMLX Paged SSD KV Cache hits across every follow-up turn!
    """

    def __init__(
        self,
        engine: VisionRAGEngine,
        *,
        doc_ids: list[str] | None = None,
        force_hires: bool = False,
        include_text_anchor: bool = True,
    ) -> None:
        self.engine = engine
        self.doc_ids = doc_ids
        model_info = engine.client.get_active_model_info()
        max_len = int(model_info.get("max_model_len") or 262144)
        self.selected, self.budget_info = engine.retriever.retrieve_full_document_pages(
            doc_ids=doc_ids, max_model_len=max_len, force_hires=force_hires
        )
        if not self.selected:
            raise RuntimeError("Keine Seiten fuer die Chat-Session geladen.")

        self._prefix_content = _build_vision_document_prefix(
            self.selected, engine.client, cfg=engine.cfg, include_text_anchor=include_text_anchor
        )
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {"role": "user", "content": self._prefix_content},
        ]
        self._initialized = False

    def ask(
        self,
        question: str,
        *,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> QueryResult:
        if not self._initialized:
            self.messages[1] = {
                "role": "user",
                "content": self._prefix_content + [{"type": "text", "text": f"\n\nNUTZERFRAGE:\n{question}"}],
            }
            self._initialized = True
        else:
            self.messages.append({"role": "user", "content": question})

        answer, reasoning, telemetry = self.engine._run_completion(
            self.messages, max_tokens=12288, stream=stream, on_token=on_token, on_reasoning=on_reasoning
        )
        self.messages.append({"role": "assistant", "content": answer})

        refs = [r for r, _ in self.selected]
        rows = [row for _, row in self.selected]
        verification = verify_answer(answer, refs, rows)
        result = QueryResult(
            mode="full_vision",
            question=question,
            answer=answer,
            reasoning_content=reasoning,
            selected_pages=refs,
            telemetry=telemetry,
            verification=verification,
        )
        self.engine.store.log_query(result, doc_ids=self.doc_ids)
        return result
