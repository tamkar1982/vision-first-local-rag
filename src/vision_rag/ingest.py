"""Zero-data-loss PDF ingestion: fast dual-res rendering + parallel VLM extraction + X-page blocks + Qdrant 3-level sync."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

import pymupdf
from PIL import Image

from .config import Settings, settings
from .embeddings import LocalEmbedder
from .omlx_client import OMLXClient
from .qdrant_store import QdrantHierarchyStore
from .schemas import BlockSummary, CrossReference, DocumentSummary, PageExtraction
from .store import VisionRAGStore


_XREF_PAGE_RE = re.compile(r"\b(?:page|pages|p\.|pp\.|seite|s\.)\s*(\d{1,4})\b", flags=re.IGNORECASE)
_XREF_SEC_RE = re.compile(
    r"\b(?:Figure|Fig\.|Table|Section|Appendix|Chapter|Abbildung|Tabelle|Kapitel)\s+[A-Z0-9][A-Za-z0-9.\-]*",
    flags=re.IGNORECASE,
)


def _detect_printed_page_offset(pdf: pymupdf.Document) -> int:
    """
    Detect median (pdf_page_number - printed_page_number) offset using PDF page labels
    and numeric footer lines across body pages (e.g. NASA SE Handbook: PDF p.34 = printed p.21 -> offset +13).
    """
    diffs: list[int] = []
    n = len(pdf)
    if n < 5:
        return 0
    sample_start = min(10, n // 4)
    sample_end = min(n, sample_start + 70)
    for idx in range(sample_start, sample_end):
        pdf_pnum = idx + 1
        page = pdf[idx]
        lbl = (page.get_label() or "").strip()
        if lbl.isdigit():
            d = pdf_pnum - int(lbl)
            if 0 <= d <= 50:
                diffs.append(d)
                continue
        # Fallback: inspect first/last 2 lines (including running headers/footers with \x1f separators)
        lines = [ln.strip() for ln in (page.get_text("text") or "").splitlines() if ln.strip()]
        candidates = lines[:2] + lines[-2:]
        for cand in candidates:
            m = re.search(r"(?:^|[\s\x1f]|page\s+|p\.?\s*|seite\s+|s\.?\s*)(\d{1,4})$", cand, flags=re.IGNORECASE)
            if m:
                printed = int(m.group(1))
                d = pdf_pnum - printed
                if 0 <= d <= 50:
                    diffs.append(d)
                    break
    if len(diffs) < 3:
        return 0
    diffs.sort()
    return diffs[len(diffs) // 2]


def resolve_block_size(total_pages: int, requested: int | None = None) -> int:
    """Auto-adaptive X-page block size unless explicitly overridden by user."""
    if requested is not None and requested > 0:
        return requested
    if total_pages <= 16:
        return 4
    if total_pages <= 80:
        return 10
    return 12


def _find_template_drawing_rects(pdf: pymupdf.Document) -> set[tuple[float, float, float, float]]:
    """
    Detect repeated master/template drawings (identical bounding box on >=40% of pages, e.g.
    eBook page borders, header/footer bars, corporate logos) so they don't trigger false VLM calls.
    """
    total = len(pdf)
    if total < 4:
        return set()
    freq: Counter[tuple[float, float, float, float]] = Counter()
    for page in pdf:
        seen: set[tuple[float, float, float, float]] = set()
        for d in page.get_drawings():
            r = d.get("rect")
            if r is not None:
                key = (round(r.x0, 0), round(r.y0, 0), round(r.x1, 0), round(r.y1, 0))
                seen.add(key)
        for k in seen:
            freq[k] += 1
    threshold = max(3, int(total * 0.4))
    return {k for k, cnt in freq.items() if cnt >= threshold}


def _classify_page_visual(
    page: pymupdf.Page,
    native_text: str,
    template_rects: set[tuple[float, float, float, float]] | None = None,
) -> tuple[bool, list[str]]:
    """
    Conservative template-aware detector: returns (needs_vlm, trigger_reasons).
    Ignores repeated master-page template chrome, 1-2.5pt divider hairlines, full-page backgrounds,
    and tiny header/footer page numbers — while routing EVERY real image, table, diagram,
    callout box, scan, or body footnote (<7.8pt) to Qwen4-35B Vision.
    """
    triggers: list[str] = []
    tpl = template_rects or set()
    pw, ph = float(page.rect.width or 1.0), float(page.rect.height or 1.0)

    imgs = len(page.get_images())
    if imgs > 0:
        triggers.append(f"images={imgs}")

    content_drawings = 0
    for d in page.get_drawings():
        r = d.get("rect")
        if r is not None:
            key = (round(r.x0, 0), round(r.y0, 0), round(r.x1, 0), round(r.y1, 0))
            if key in tpl:
                continue
            w = r.x1 - r.x0
            h = r.y1 - r.y0
            # Skip decorative 1-2.5pt horizontal/vertical divider hairlines
            if w <= 2.5 or h <= 2.5:
                continue
            # Skip full-page background fills
            if w >= 0.92 * pw and h >= 0.92 * ph:
                continue
        content_drawings += 1
    if content_drawings > 2:
        triggers.append(f"content_drawings={content_drawings}")

    tables = len(page.find_tables().tables)
    if tables > 0:
        triggers.append(f"tables={tables}")

    if len(native_text.strip()) < 200:
        triggers.append(f"low_text={len(native_text.strip())}")

    # Check tiny footnote fonts ONLY in the content body (excluding top/bottom 8% running headers/footers)
    body_min_font = 99.0
    for blk in page.get_text("dict").get("blocks", []):
        bbox = blk.get("bbox")
        if bbox and (bbox[3] < 0.08 * ph or bbox[1] > 0.92 * ph):
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                if sp.get("text", "").strip():
                    body_min_font = min(body_min_font, float(sp.get("size", 99.0)))
    if body_min_font < 7.8:
        triggers.append(f"body_min_font={body_min_font:.1f}pt")

    return len(triggers) > 0, triggers


def _build_fast_prose_extraction(native_text: str, total_pages: int) -> PageExtraction:
    """Lossless deterministic extraction for undeniably pure-prose pages (page images still kept for Q&A)."""
    lines = [ln.strip() for ln in native_text.splitlines() if ln.strip()]
    title = lines[0][:140] if lines else ""
    summary = re.sub(r"\s+", " ", native_text).strip()[:450]

    xrefs: list[CrossReference] = []
    seen: set[str] = set()
    for m in _XREF_PAGE_RE.finditer(native_text):
        pnum = int(m.group(1))
        if 1 <= pnum <= total_pages and m.group(0) not in seen:
            seen.add(m.group(0))
            xrefs.append(CrossReference(raw_text=m.group(0), target_page=pnum))
    for m in _XREF_SEC_RE.finditer(native_text):
        raw = m.group(0)
        if raw not in seen:
            seen.add(raw)
            xrefs.append(CrossReference(raw_text=raw, target_page=None, target_section=raw))

    return PageExtraction(
        page_title=title,
        document_type="prose_fast_indexed",
        full_summary=summary,
        cross_references=xrefs[:25],
        visual_density="low",
        has_unreadable_regions=False,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_doc_id(filename: str, sha256: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(filename).stem).strip("_").lower()[:36]
    return f"{stem}_{sha256[:8]}"


def _render_page_image(
    page: pymupdf.Page,
    out_path: Path,
    dpi: int,
    max_dim: int,
    img_format: str,
    jpeg_quality: int,
) -> tuple[int, int]:
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    if max(img.width, img.height) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if img_format.lower() in {"jpg", "jpeg"}:
        img.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
    else:
        img.save(out_path, format="PNG", optimize=True)
    return img.width, img.height


def _chunk_text_baseline(text: str, chunk_chars: int = 1600, overlap_chars: int = 250) -> list[str]:
    """Classical ~400-512 token sliding-window text chunker for honest baseline comparison."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_chars)
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(0, end - overlap_chars)
    return chunks


class VisionPDFIngestor:
    """Ingests every PDF page into 3-level Qdrant memory (page + X-page block + document) with parallel workers & audit."""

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

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        *,
        force: bool = False,
        block_size: int | None = None,
        rebuild_blocks: bool = False,
        workers: int = 6,
        smart_routing: bool = True,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        path = Path(pdf_path).resolve()
        if not path.exists() or path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"PDF not found or invalid extension: {path}")

        max_workers = max(1, min(workers, 12))
        sha256 = _sha256_file(path)
        existing = self.store.get_document_by_sha256(sha256)

        if existing and existing.get("status") == "complete" and not force and not rebuild_blocks:
            blk_check = resolve_block_size(int(existing["total_pages"]), block_size)
            q_counts = self.qdrant.count_by_level(existing["doc_id"])
            expected_blocks = math.ceil(existing["total_pages"] / blk_check)
            if (
                q_counts["page"] == existing["total_pages"]
                and q_counts["block"] == expected_blocks
                and q_counts["document"] == 1
            ):
                return {
                    "doc_id": existing["doc_id"],
                    "filename": existing["filename"],
                    "skipped": True,
                    "reason": "already_ingested_complete_with_qdrant",
                    "total_pages": existing["total_pages"],
                    "qdrant_counts": q_counts,
                }

        doc_id = existing["doc_id"] if existing else _make_doc_id(path.name, sha256)
        doc_pages_dir = self.cfg.pages_dir / doc_id
        doc_pages_dir.mkdir(parents=True, exist_ok=True)
        ext = "jpg" if self.cfg.vision_image_format.lower() in {"jpg", "jpeg"} else "png"

        pdf = pymupdf.open(str(path))
        total_pages = len(pdf)
        blk_size = resolve_block_size(total_pages, block_size)
        printed_page_offset = _detect_printed_page_offset(pdf)
        template_rects = _find_template_drawing_rects(pdf) if smart_routing else set()
        self.store.upsert_document(
            doc_id=doc_id,
            filename=path.name,
            source_path=str(path),
            sha256=sha256,
            total_pages=total_pages,
            file_size_bytes=path.stat().st_size,
            extraction_model=self.client.model,
            status="in_progress",
        )

        failed_pages: list[dict[str, Any]] = []
        total_tokens = 0
        total_time_s = 0.0
        raw_text_chunks: list[tuple[int, int, str]] = []
        jobs_to_extract: list[dict[str, Any]] = []
        done_count = 0
        fast_prose_count = 0
        vlm_routed_count = 0

        # ===== STAGE 1A: Fast Sequential Dual-Res Rendering + Conservative Smart Page Routing =====
        try:
            for idx in range(total_pages):
                page_num = idx + 1
                page = pdf[idx]

                prev_page = self.store.get_page(doc_id, page_num)
                if (
                    prev_page
                    and prev_page["extraction_ok"] == 1
                    and Path(prev_page["std_image_path"]).exists()
                    and Path(prev_page["hires_image_path"]).exists()
                    and not force
                ):
                    for c_i, c_txt in enumerate(_chunk_text_baseline(prev_page["native_text"])):
                        raw_text_chunks.append((page_num, c_i, c_txt))
                    done_count += 1
                    continue

                std_path = doc_pages_dir / f"page_{page_num:04d}_std.{ext}"
                hires_path = doc_pages_dir / f"page_{page_num:04d}_hires.{ext}"

                if not std_path.exists() or force:
                    w_std, h_std = _render_page_image(
                        page, std_path, self.cfg.vision_std_dpi, self.cfg.vision_std_max_dim,
                        self.cfg.vision_image_format, self.cfg.vision_jpeg_quality,
                    )
                else:
                    with Image.open(std_path) as im:
                        w_std, h_std = im.size

                if not hires_path.exists() or force:
                    _render_page_image(
                        page, hires_path, self.cfg.vision_hires_dpi, self.cfg.vision_hires_max_dim,
                        self.cfg.vision_image_format, self.cfg.vision_jpeg_quality,
                    )

                native_text = page.get_text("text") or ""
                for c_i, c_txt in enumerate(_chunk_text_baseline(native_text)):
                    raw_text_chunks.append((page_num, c_i, c_txt))

                needs_vlm = True
                if smart_routing:
                    needs_vlm, _triggers = _classify_page_visual(page, native_text, template_rects)

                if not needs_vlm:
                    fast_ext = _build_fast_prose_extraction(native_text, total_pages)
                    self.store.upsert_page(
                        doc_id=doc_id,
                        page_number=page_num,
                        std_image_path=str(std_path),
                        hires_image_path=str(hires_path),
                        width_px=w_std,
                        height_px=h_std,
                        native_text=native_text,
                        extraction=fast_ext,
                        extraction_tokens=0,
                        extraction_time_s=0.0,
                        extraction_ok=True,
                    )
                    fast_prose_count += 1
                    done_count += 1
                else:
                    vlm_routed_count += 1
                    jobs_to_extract.append(
                        {
                            "page_num": page_num,
                            "std_path": std_path,
                            "hires_path": hires_path,
                            "w_std": w_std,
                            "h_std": h_std,
                            "native_text": native_text,
                        }
                    )
        finally:
            pdf.close()

        if progress_cb:
            progress_cb(
                done_count,
                total_pages,
                f"Ebene 1 — {fast_prose_count} Prose-Seiten lokal indexiert, {len(jobs_to_extract)} visuelle Seiten an VLM ({max_workers} Worker)...",
            )

        # ===== STAGE 1B: Parallel Zero-Loss VLM Extraction (Thread-Safe Main-Thread SQLite Writes) =====
        def _extract_worker(job: dict[str, Any]) -> tuple[dict[str, Any], Any, Any, str]:
            try:
                extraction, tel = self.client.extract_page_structured(
                    image_path=job["std_path"],
                    doc_filename=path.name,
                    page_number=job["page_num"],
                    total_pages=total_pages,
                    native_text_hint=job["native_text"],
                )
                if extraction.has_unreadable_regions:
                    extraction_hr, tel_hr = self.client.extract_page_structured(
                        image_path=job["hires_path"],
                        doc_filename=path.name,
                        page_number=job["page_num"],
                        total_pages=total_pages,
                        native_text_hint=job["native_text"],
                        index_max_dim=self.cfg.vision_hires_max_dim,
                    )
                    extraction = extraction_hr
                    tel.total_tokens += tel_hr.total_tokens
                    tel.wall_time_s = round(tel.wall_time_s + tel_hr.wall_time_s, 3)
                return job, extraction, tel, ""
            except Exception as exc:
                return job, None, None, str(exc)

        if jobs_to_extract:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_extract_worker, j) for j in jobs_to_extract]
                for fut in as_completed(futures):
                    job, extraction, tel, err = fut.result()
                    done_count += 1
                    pnum = job["page_num"]
                    if extraction is not None and not err:
                        self.store.upsert_page(
                            doc_id=doc_id,
                            page_number=pnum,
                            std_image_path=str(job["std_path"]),
                            hires_image_path=str(job["hires_path"]),
                            width_px=job["w_std"],
                            height_px=job["h_std"],
                            native_text=job["native_text"],
                            extraction=extraction,
                            extraction_tokens=tel.total_tokens,
                            extraction_time_s=tel.wall_time_s,
                            extraction_ok=True,
                        )
                        total_tokens += tel.total_tokens
                        total_time_s += tel.wall_time_s
                    else:
                        failed_pages.append({"page": pnum, "error": err})
                        self.store.upsert_page(
                            doc_id=doc_id,
                            page_number=pnum,
                            std_image_path=str(job["std_path"]),
                            hires_image_path=str(job["hires_path"]),
                            width_px=job["w_std"],
                            height_px=job["h_std"],
                            native_text=job["native_text"],
                            extraction=None,
                            extraction_tokens=0,
                            extraction_time_s=0.0,
                            extraction_ok=False,
                            error_message=err,
                        )
                    if progress_cb:
                        progress_cb(
                            done_count,
                            total_pages,
                            f"Ebene 1 — {done_count}/{total_pages} Seiten extrahiert (zuletzt S.{pnum})",
                        )

        stored_pages = self.store.get_pages_for_docs([doc_id])

        # ===== LEVEL 2: Parallel X-Page Context Blocks (every `blk_size` pages) =====
        existing_blocks = self.store.get_context_blocks(doc_id)
        expected_blocks = math.ceil(total_pages / blk_size)
        block_records: list[tuple[int, BlockSummary, int]] = []

        if existing_blocks and len(existing_blocks) == expected_blocks and not force and not rebuild_blocks:
            for b in existing_blocks:
                block_records.append(
                    (int(b["block_index"]), BlockSummary.model_validate_json(b["summary_json"]), int(b["tokens_used"]))
                )
        else:
            block_groups: list[tuple[int, int, int, list[tuple[int, str]]]] = []
            for b_idx, start_i in enumerate(range(0, len(stored_pages), blk_size), start=1):
                group = stored_pages[start_i : start_i + blk_size]
                p_start = int(group[0]["page_number"])
                p_end = int(group[-1]["page_number"])
                block_groups.append(
                    (b_idx, p_start, p_end, [(int(p["page_number"]), p["searchable_text"]) for p in group])
                )

            def _block_worker(item: tuple[int, int, int, list[tuple[int, str]]]):
                b_idx, p_start, p_end, p_texts = item
                bsum, btel = self.client.summarize_page_block(
                    doc_filename=path.name,
                    page_start=p_start,
                    page_end=p_end,
                    page_texts=p_texts,
                )
                return b_idx, bsum, btel

            done_blocks = 0
            with ThreadPoolExecutor(max_workers=min(max_workers, 4)) as pool:
                futs = [pool.submit(_block_worker, g) for g in block_groups]
                for fut in as_completed(futs):
                    b_idx, bsum, btel = fut.result()
                    done_blocks += 1
                    total_tokens += btel.total_tokens
                    total_time_s += btel.wall_time_s
                    block_records.append((b_idx, bsum, btel.total_tokens))
                    if progress_cb:
                        progress_cb(
                            done_blocks,
                            expected_blocks,
                            f"Ebene 2 — Kontextblock {done_blocks}/{expected_blocks} (S.{bsum.page_start}-{bsum.page_end})",
                        )

            block_records.sort(key=lambda x: x[0])
            self.store.replace_context_blocks(doc_id, block_records)

        # ===== LEVEL 3: Whole-Document Overview =====
        existing_doc_sum = self.store.get_document_summary(doc_id)
        if existing_doc_sum and not force and not rebuild_blocks:
            doc_summary = DocumentSummary.model_validate_json(existing_doc_sum["summary_json"])
        else:
            if progress_cb:
                progress_cb(total_pages, total_pages, "Ebene 3 — Gesamt-Dokumentuebersicht erstellen...")
            doc_summary, d_tel = self.client.summarize_document(
                doc_filename=path.name,
                total_pages=total_pages,
                block_texts=[b.to_searchable_text() for _, b, _ in block_records],
            )
            total_tokens += d_tel.total_tokens
            total_time_s += d_tel.wall_time_s
            self.store.upsert_document_summary(doc_id, doc_summary, d_tel.total_tokens)

        # ===== Embed & Sync ALL 3 Levels into Qdrant (plus SQLite mirror & Text Baseline) =====
        if progress_cb:
            progress_cb(total_pages, total_pages, "Erstelle Embeddings & synchronisiere alle 3 Ebenen in Qdrant...")

        self.qdrant.delete_document_points(doc_id)
        qdrant_batch: list[tuple[str, Any, dict[str, Any]]] = []

        # Level 1 vectors (pages)
        page_texts = [p["searchable_text"] for p in stored_pages]
        p_vecs = self.embedder.embed_passages(page_texts)
        for p, vec in zip(stored_pages, p_vecs):
            self.store.upsert_page_embedding(int(p["id"]), self.embedder.model_name, vec)
            try:
                ext_obj = json.loads(p.get("extraction_json") or "{}")
                title = ext_obj.get("page_title", "")
            except json.JSONDecodeError:
                title = ""
            try:
                xrefs = json.loads(p.get("cross_ref_pages_json") or "[]")
            except json.JSONDecodeError:
                xrefs = []
            qdrant_batch.append(
                self.qdrant.make_page_point(
                    page_id=int(p["id"]),
                    doc_id=doc_id,
                    filename=path.name,
                    page_number=int(p["page_number"]),
                    vector=vec,
                    visual_density=p.get("visual_density", "medium"),
                    cross_ref_pages=xrefs,
                    title=title,
                    searchable_text=p["searchable_text"],
                )
            )

        # Level 2 vectors (X-page context blocks)
        block_texts = [b.to_searchable_text() for _, b, _ in block_records]
        b_vecs = self.embedder.embed_passages(block_texts)
        for (b_idx, b_sum, _), b_txt, vec in zip(block_records, block_texts, b_vecs):
            qdrant_batch.append(
                self.qdrant.make_block_point(
                    block_index=b_idx,
                    doc_id=doc_id,
                    filename=path.name,
                    page_start=b_sum.page_start,
                    page_end=b_sum.page_end,
                    title=b_sum.block_title,
                    searchable_text=b_txt,
                    vector=vec,
                )
            )

        # Level 3 vector (whole document)
        doc_txt = doc_summary.to_searchable_text()
        d_vec = self.embedder.embed_passages([doc_txt])[0]
        qdrant_batch.append(
            self.qdrant.make_document_point(
                doc_id=doc_id,
                filename=path.name,
                total_pages=total_pages,
                title=doc_summary.document_title or path.name,
                searchable_text=doc_txt,
                vector=d_vec,
            )
        )

        self.qdrant.upsert_points(qdrant_batch)

        # Rebuild honest Text-Chunk baseline index
        if raw_text_chunks:
            c_vecs = self.embedder.embed_passages([txt for _, _, txt in raw_text_chunks])
            packed = [
                (pnum, cidx, txt, vec)
                for (pnum, cidx, txt), vec in zip(raw_text_chunks, c_vecs)
            ]
            self.store.replace_text_chunks_for_doc(doc_id, packed)
        else:
            self.store.replace_text_chunks_for_doc(doc_id, [])

        # Strict 3-Level Completeness Audit
        ok_pages = [p for p in stored_pages if p["extraction_ok"] == 1]
        missing_images = [
            p["page_number"]
            for p in stored_pages
            if not Path(p["std_image_path"]).exists() or not Path(p["hires_image_path"]).exists()
        ]
        q_counts = self.qdrant.count_by_level(doc_id)
        all_complete = (
            len(stored_pages) == total_pages
            and len(ok_pages) == total_pages
            and len(missing_images) == 0
            and len(failed_pages) == 0
            and q_counts["page"] == total_pages
            and q_counts["block"] == expected_blocks
            and q_counts["document"] == 1
        )

        audit = {
            "total_pdf_pages": total_pages,
            "printed_page_offset": printed_page_offset,
            "pages_rendered": len(stored_pages),
            "pages_extracted_ok": len(ok_pages),
            "smart_routing_enabled": smart_routing,
            "vlm_routed_pages": vlm_routed_count,
            "fast_prose_pages": fast_prose_count,
            "block_size_pages": blk_size,
            "blocks_created": len(block_records),
            "document_summary_created": True,
            "qdrant_counts": q_counts,
            "baseline_text_chunks": len(raw_text_chunks),
            "missing_images": missing_images,
            "failed_pages": failed_pages,
            "total_extraction_tokens": total_tokens,
            "total_extraction_time_s": round(total_time_s, 2),
            "completeness_passed": all_complete,
        }
        status = "complete" if all_complete else "incomplete"
        self.store.finalize_document_audit(
            doc_id, audit, status, printed_page_offset=printed_page_offset
        )

        return {
            "doc_id": doc_id,
            "filename": path.name,
            "skipped": False,
            "status": status,
            "audit": audit,
        }
