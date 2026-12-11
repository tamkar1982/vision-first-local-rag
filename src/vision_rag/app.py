"""Interactive Streamlit Web UI for 3-Level Qdrant Vision-First RAG with side-by-side PDF page viewer."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from vision_rag.config import settings
from vision_rag.engine import HybridVisionChatSession, VisionChatSession, VisionRAGEngine
from vision_rag.ingest import VisionPDFIngestor
from vision_rag.omlx_client import OMLXClient
from vision_rag.qdrant_store import QdrantHierarchyStore
from vision_rag.store import VisionRAGStore


st.set_page_config(
    page_title="3-Ebenen Qdrant Vision-RAG — OMLX Qwen4-35B",
    page_icon="🔍",
    layout="wide",
)

st.title("3-Ebenen Qdrant Vision-First RAG (OMLX + Qwen4-35B-A3B)")
st.caption(
    "Einzelseiten + X-Seiten-Kontextbloecke + Dokument-Uebersicht in Qdrant — "
    "kompaktes Kontextfenster ohne Detail- oder Zusammenhangsverlust"
)


@st.cache_resource
def get_services():
    store = VisionRAGStore()
    qdrant = QdrantHierarchyStore()
    client = OMLXClient()
    engine = VisionRAGEngine(store=store, qdrant=qdrant, client=client)
    ingestor = VisionPDFIngestor(store=store, qdrant=qdrant, client=client, embedder=engine.embedder)
    return store, qdrant, client, engine, ingestor


store, qdrant, client, engine, ingestor = get_services()

# ===== Sidebar: Status, Qdrant Stats, Upload & Controls =====
with st.sidebar:
    st.header("1. OMLX & Qdrant Status")
    try:
        m_info = client.get_active_model_info()
        max_len = int(m_info.get("max_model_len") or 262144)
        st.success(f"OMLX: `{m_info.get('id')}`")
        st.caption(f"Max Kontext: `{max_len:,}` Tokens")
    except Exception as exc:
        st.error(f"OMLX Fehler: {exc}")

    qc = qdrant.count_by_level()
    st.info(
        f"**Qdrant Vektoren:** {qc['total']} gesamt  \n"
        f"Pages: `{qc['page']}` · X-Seiten-Bloecke: `{qc['block']}` · Dokumente: `{qc['document']}`"
    )

    st.divider()
    st.header("2. PDF hochladen & indizieren")
    uploaded = st.file_uploader("PDF-Datei auswaehlen", type=["pdf"])
    block_size = st.number_input("Seiten pro Kontextblock (0 = Auto: 4 / 10 / 12)", min_value=0, max_value=25, value=0)
    smart_routing = st.checkbox("Smart-Routing (Prose schnell, Bilder/Tabellen/Boxen an VLM)", value=True)
    force_reingest = st.checkbox("Erneut einlesen (Force)", value=False)
    if uploaded is not None and st.button("Verlustfrei in 3 Ebenen indizieren", type="primary"):
        save_path = settings.resolved_data_dir / "uploads" / uploaded.name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(uploaded.getvalue())
        prog_bar = st.progress(0.0, text="Starte 3-Ebenen-Ingestion...")

        def _cb(cur: int, tot: int, msg: str):
            prog_bar.progress(min(cur / max(tot, 1), 1.0), text=msg)

        res = ingestor.ingest_pdf(
            save_path,
            force=force_reingest,
            block_size=int(block_size) if int(block_size) > 0 else None,
            smart_routing=smart_routing,
            progress_cb=_cb,
        )
        if res.get("skipped"):
            st.info(f"Bereits vollstaendig in Qdrant indiziert: `{res['doc_id']}`")
        else:
            audit = res["audit"]
            if audit["completeness_passed"]:
                st.success(
                    f"100% erfasst: {audit['pages_extracted_ok']} Seiten + "
                    f"{audit['blocks_created']} Kontextbloecke + Dokument-Uebersicht"
                )
            else:
                st.warning(f"Unvollstaendig: {audit['failed_pages']}")
        st.rerun()

    st.divider()
    st.header("3. Abfrage-Modus")
    docs = store.list_documents()
    doc_options = {
        f"{d['filename']} ({d['extracted_pages']}/{d['total_pages']} S. · {d.get('block_count', 0)} Bloecke)": d["doc_id"]
        for d in docs
    }
    selected_labels = st.multiselect("Dokumente eingrenzen (leer = alle)", list(doc_options.keys()))
    selected_doc_ids = [doc_options[lbl] for lbl in selected_labels] or None

    mode = st.radio(
        "Architektur-Modus",
        options=["hybrid_vision", "full_vision", "text_chunk_baseline"],
        format_func=lambda x: {
            "hybrid_vision": "3-Ebenen Qdrant Vision RAG (Kompakter Kontext, 100% skalierbar)",
            "full_vision": "Full Long-Context Vision (Alle Seiten + OMLX KV-Cache)",
            "text_chunk_baseline": "Klassisches Text-Chunk RAG (Baseline)",
        }[x],
    )
    max_vision_pages = st.slider("Max. Seitenbilder pro Frage (Hybrid)", 2, 16, settings.max_vision_pages)
    window_rad = st.slider("Nachbarseiten-Fenster (p±N)", 0, 3, 1)
    force_hires = st.checkbox("High-Res (250 DPI) erzwingen", value=False)

    if st.button("Chat-Session zuruecksetzen"):
        st.session_state.pop("history", None)
        st.session_state.pop("vision_session", None)
        st.session_state.pop("hybrid_session", None)
        st.rerun()


# ===== Main Chat & Visual Evidence Area =====
if not docs:
    st.info("Noch keine PDFs in der Datenbank. Lade links ein PDF hoch oder fuehre `uv run vision-rag benchmark` aus.")
    st.stop()

if "history" not in st.session_state:
    st.session_state["history"] = []

for entry in st.session_state["history"]:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        col_ans, col_vis = st.columns([3, 2])
        with col_ans:
            st.markdown(entry["answer"])
            tel = entry["telemetry"]
            ver = entry["verification"]
            mems = entry.get("context_memories") or []
            if mems:
                st.caption(
                    "Qdrant-Kontextbloecke: "
                    + " | ".join(f"{m['level']} S.{m['page_start']}-{m['page_end']} ({m['score']})" for m in mems)
                )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("TTFT", f"{tel['ttft_s']:.2f} s")
            m2.metric("Prompt / Cached", f"{tel['prompt_tokens']:,} / {tel['cached_tokens']:,}")
            m3.metric("Gen Speed", f"{tel['gen_tok_s']:.0f} tok/s")
            m4.metric("Check", "PASS" if ver["passed"] else "HINWEIS")
            if ver["notes"]:
                st.caption("Pruefhinweise: " + " | ".join(ver["notes"]))
        with col_vis:
            st.caption(f"Visuelle Primaerquellen ({len(entry['pages'])} Seitenbilder)")
            for p in entry["pages"]:
                if p.get("image_path") and Path(p["image_path"]).exists():
                    st.image(
                        p["image_path"],
                        caption=f"{p['filename']} — S. {p['page_number']} ({p['reason']} · {p['resolution']})",
                        use_container_width=True,
                    )

prompt = st.chat_input("Stelle eine Detail- oder Ueberblicksfrage zu deinen PDFs...")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        stream_box = st.empty()
        buf: list[str] = []

        def _on_reasoning(_tok: str) -> None:
            if not buf:
                stream_box.caption("Qwen4 analysiert Seitenbilder & Kontextbloecke...")

        def _on_token(tok: str) -> None:
            buf.append(tok)
            stream_box.markdown("".join(buf) + " ▌")

        if mode == "full_vision":
            sess_key = (tuple(selected_doc_ids or []), force_hires)
            if (
                "vision_session" not in st.session_state
                or st.session_state.get("vision_session_key") != sess_key
            ):
                st.session_state["vision_session"] = VisionChatSession(
                    engine, doc_ids=selected_doc_ids, force_hires=force_hires
                )
                st.session_state["vision_session_key"] = sess_key
            res = st.session_state["vision_session"].ask(
                prompt, stream=True, on_token=_on_token, on_reasoning=_on_reasoning
            )
        elif mode == "hybrid_vision":
            h_key = (tuple(selected_doc_ids or []), max_vision_pages, window_rad, force_hires)
            if (
                "hybrid_session" not in st.session_state
                or st.session_state.get("hybrid_session_key") != h_key
            ):
                st.session_state["hybrid_session"] = HybridVisionChatSession(
                    engine,
                    doc_ids=selected_doc_ids,
                    top_k=min(4, max_vision_pages),
                    window_radius=window_rad,
                    max_vision_pages=max_vision_pages,
                    force_hires=force_hires,
                )
                st.session_state["hybrid_session_key"] = h_key
            res = st.session_state["hybrid_session"].ask(
                prompt, stream=True, on_token=_on_token, on_reasoning=_on_reasoning
            )
        else:
            res = engine.ask(
                prompt,
                mode=mode,  # type: ignore[arg-type]
                doc_ids=selected_doc_ids,
                top_k=min(4, max_vision_pages),
                window_radius=window_rad,
                max_vision_pages=max_vision_pages,
                force_hires=force_hires,
                stream=True,
                on_token=_on_token,
                on_reasoning=_on_reasoning,
            )
        stream_box.markdown(res.answer)

        st.session_state["history"].append(
            {
                "question": prompt,
                "answer": res.answer,
                "telemetry": res.telemetry.model_dump(),
                "verification": res.verification.model_dump(),
                "context_memories": [m.model_dump() for m in res.context_memories],
                "pages": [p.model_dump() for p in res.selected_pages],
            }
        )
        st.rerun()
