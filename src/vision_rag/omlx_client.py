"""OMLX v0.8.5 OpenAI-compatible client with vision, prefix-cache-friendly schemas, and thinking toggle."""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import re
import time
from pathlib import Path
from typing import Any, Callable

import httpx
from openai import OpenAI
from PIL import Image
from pydantic import ValidationError

from .config import Settings, settings
from .schemas import BlockSummary, DocumentSummary, OMLXTelemetry, PageExtraction


# Pre-compute static schemas once so OMLX prefix-caches the system prompt across all pages/blocks!
_PAGE_SCHEMA_JSON = json.dumps(PageExtraction.model_json_schema(), ensure_ascii=False)
_BLOCK_SCHEMA_JSON = json.dumps(BlockSummary.model_json_schema(), ensure_ascii=False)
_DOC_SCHEMA_JSON = json.dumps(DocumentSummary.model_json_schema(), ensure_ascii=False)

_PAGE_VISUAL_DELTA_SYSTEM_PROMPT = (
    "Du bist ein schneller, praeziser Visual-Delta-Indexer fuer ein Vision-RAG-System. "
    "Der Fliesstext dieser Seite ist BEREITS vollstaendig und verlustfrei im nativen PDF-Textlayer gespeichert! "
    "REGELN:\n"
    "1. Wiederhole KEINEN normalen Fliesstext und lasse verbatim_key_facts, entities und exact_numbers_and_metrics "
    "LEER ([]), ausser Werte stehen AUSSCHLIESSLICH in einer Grafik/Tabelle/Fussnote und NICHT im Textlayer.\n"
    "2. Erfasse dafuer KOMPAKT und VOLLSTAENDIG:\n"
    "   - page_title, section_hierarchy, document_type, full_summary (max. 2 kurze Saetze)\n"
    "   - visual_elements: JEDES echte Diagramm, Foto, Tastatur-/Notenbild, Flowchart, Ampel-Farbcodierung, Stempel inkl. ablesbarer Werte\n"
    "   - tables: NUR wenn eine Tabelle visuell/mehrspaltig ist oder Farben enthaelt\n"
    "   - footnotes_and_warnings: wichtige Fussnoten, Warnhinweise, Ausnahmen\n"
    "   - cross_references: Verweise auf andere Seiten/Kapitel/Figuren\n"
    "   - keywords (5-8 zentrale Suchbegriffe), visual_density ('low'|'medium'|'high'), has_unreadable_regions (true/false).\n"
    "3. Antworte AUSSCHLIESSLICH mit einem kompakten, flachen JSON-Objekt (KEIN JSON-Schema!):\n"
    '{\n'
    '  "page_title": "",\n'
    '  "section_hierarchy": [],\n'
    '  "document_type": "",\n'
    '  "full_summary": "",\n'
    '  "verbatim_key_facts": [],\n'
    '  "entities": [],\n'
    '  "tables": [],\n'
    '  "visual_elements": [{"element_type": "diagram", "title": "", "description": "", "axes_or_legend": "", "extracted_values": [], "color_semantics": ""}],\n'
    '  "exact_numbers_and_metrics": [],\n'
    '  "footnotes_and_warnings": [],\n'
    '  "cross_references": [{"raw_text": "", "target_page": null, "target_section": ""}],\n'
    '  "keywords": [],\n'
    '  "visual_density": "medium",\n'
    '  "has_unreadable_regions": false\n'
    '}'
)

_PAGE_EXTRACT_SYSTEM_PROMPT = (
    "Du bist ein praeziser technischer Dokumenten-Indexer fuer ein Vision-RAG-System (gescannte/bildlastige Seite). "
    "Erfasse ALLE sichtbaren Inhalte vollstaendig und kompakt: Ueberschriften, Zusammenfassung, alle Texte/Fakten, "
    "Tabellen, Diagramme/Kurven/Fotos/Farben inkl. ablesbarer Werte, Fussnoten, Kennzahlen und Querverweise. "
    "Antworte AUSSCHLIESSLICH mit einem gueltigen, flachen JSON-Objekt gemaess Schema:\n"
    f"{_PAGE_SCHEMA_JSON}"
)

_BLOCK_SUMMARY_SYSTEM_PROMPT = (
    "Du erstellst einen verlustfreien, kompakten Kontextblock (Ebene 2) fuer eine Qdrant-Vektordatenbank. "
    "Verdichte die folgenden aufeinanderfolgenden Seiten so, dass KEINE wichtige Kennzahl, KEIN Diagrammwert, "
    "KEIN Ampelstatus, KEINE Fussnote/Ausnahme und KEIN Querverweis verloren geht. "
    "Halte jeden Stichpunkt kurz und praezise mit Seitenzahl (S. X). "
    "Antworte AUSSCHLIESSLICH mit einem flachen JSON-Objekt in exakt diesem Format (KEIN JSON-Schema!):\n"
    '{\n'
    '  "block_title": "Kurzer Titel dieses Abschnitts",\n'
    '  "page_start": 1,\n'
    '  "page_end": 10,\n'
    '  "executive_summary": "3-5 dichte Saetze zum Zusammenhang dieser Seiten",\n'
    '  "key_findings_and_metrics": ["Fakt/Kennzahl mit (S. X)", "..."],\n'
    '  "visual_highlights": ["Diagramm/Grafik/Tabelle/Foto mit (S. X)", "..."],\n'
    '  "open_risks_and_constraints": ["Risiko/Fussnote/Regel/Ausnahme mit (S. X)", "..."],\n'
    '  "cross_references": ["Verweis auf andere Seiten/Kapitel/Figuren", "..."],\n'
    '  "keywords": ["Stichwort1", "Stichwort2"]\n'
    '}'
)

_DOC_SUMMARY_SYSTEM_PROMPT = (
    "Du erstellst die Gesamt-Dokumentuebersicht (Ebene 3) fuer eine Qdrant-Vektordatenbank. "
    "Fasse alle Kontextbloecke des PDFs kompakt so zusammen, dass man sofort sieht, was in welchen "
    "Kapiteln/Seiten steht, welche Risiken/Auflagen bestehen und welche zentralen Kennzahlen gelten. "
    "Gib immer Seitenzahlen (S. X) an. "
    "Antworte AUSSCHLIESSLICH mit einem flachen JSON-Objekt in exakt diesem Format (KEIN JSON-Schema!):\n"
    '{\n'
    '  "document_title": "Titel des Dokuments",\n'
    '  "overall_summary": "Kompakte Gesamtuebersicht ueber das ganze Dokument",\n'
    '  "main_sections_map": ["S. 1-10: Thema ...", "S. 11-20: Thema ..."],\n'
    '  "critical_findings_and_risks": ["Wichtiges Risiko/Regel mit (S. X)", "..."],\n'
    '  "key_metrics_overview": ["Zentrale Kennzahl/Norm mit (S. X)", "..."],\n'
    '  "keywords": ["Stichwort1", "Stichwort2"]\n'
    '}'
)


class OMLXClient:
    """Thin, transparent client for local OMLX v0.8.5 inference server."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or settings
        self.base_url = self.cfg.omlx_base_url.rstrip("/")
        self.model = self.cfg.omlx_model
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.cfg.omlx_api_key or "sk-local",
            timeout=300.0,
        )

    def list_models(self) -> list[dict[str, Any]]:
        headers = {"Authorization": f"Bearer {self.cfg.omlx_api_key}"} if self.cfg.omlx_api_key else {}
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{self.base_url}/models", headers=headers)
            resp.raise_for_status()
            return resp.json().get("data", [])

    def get_active_model_info(self) -> dict[str, Any]:
        for m in self.list_models():
            if m.get("id") == self.model:
                return m
        return {"id": self.model, "model_type": "unknown", "max_model_len": 262144}

    @staticmethod
    def encode_image_data_url(image_path: str | Path, *, max_dim: int | None = None, jpeg_quality: int = 90) -> str:
        """Encode page image as base64 data URL, optionally downscaling in-memory to max_dim for faster Vision prefill."""
        path = Path(image_path)
        if max_dim is not None:
            with Image.open(path) as img:
                if max(img.width, img.height) > max_dim:
                    resized = img.convert("RGB")
                    resized.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    resized.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    return f"data:image/jpeg;base64,{b64}"
        mime, _ = mimetypes.guess_type(str(path))
        if not mime:
            mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        raw = path.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{b64}"

    @staticmethod
    def _parse_telemetry(raw_dict: dict[str, Any], model: str, wall_time_s: float) -> OMLXTelemetry:
        usage = raw_dict.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        return OMLXTelemetry(
            model=raw_dict.get("model") or model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            cached_tokens=int(prompt_details.get("cached_tokens") or 0),
            reasoning_tokens=int(comp_details.get("reasoning_tokens") or 0),
            ttft_s=float(usage.get("time_to_first_token") or 0.0),
            total_time_s=float(usage.get("total_time") or wall_time_s),
            wall_time_s=round(wall_time_s, 3),
            prompt_tok_s=float(usage.get("prompt_tokens_per_second") or 0.0),
            gen_tok_s=float(usage.get("generation_tokens_per_second") or 0.0),
        )

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        model: str | None = None,
        enable_thinking: bool = True,
    ) -> tuple[str, str, OMLXTelemetry]:
        """Send a chat/vision completion and return (content, reasoning_content, telemetry)."""
        target_model = model or self.model
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if not enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(**kwargs)
        wall_time = time.perf_counter() - t0
        raw = resp.model_dump()
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        telemetry = self._parse_telemetry(raw, target_model, wall_time)
        return content, reasoning, telemetry

    def stream_chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 12288,
        model: str | None = None,
        enable_thinking: bool = True,
        on_token: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> tuple[str, str, OMLXTelemetry]:
        """Stream chat/vision completion with live token callbacks and full OMLX usage telemetry."""
        target_model = model or self.model
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        t0 = time.perf_counter()
        first_token_t: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        final_usage: dict[str, Any] = {}
        reported_model = target_model

        stream = self._client.chat.completions.create(**kwargs)
        for chunk in stream:
            raw = chunk.model_dump()
            if raw.get("model"):
                reported_model = raw["model"]
            if raw.get("usage"):
                final_usage = raw["usage"]
            for ch in raw.get("choices") or []:
                delta = ch.get("delta") or {}
                r_tok = delta.get("reasoning_content")
                if r_tok:
                    if first_token_t is None:
                        first_token_t = time.perf_counter() - t0
                    reasoning_parts.append(r_tok)
                    if on_reasoning:
                        on_reasoning(r_tok)
                c_tok = delta.get("content")
                if c_tok:
                    if first_token_t is None:
                        first_token_t = time.perf_counter() - t0
                    content_parts.append(c_tok)
                    if on_token:
                        on_token(c_tok)

        wall_time = time.perf_counter() - t0
        telemetry = self._parse_telemetry(
            {"model": reported_model, "usage": final_usage}, target_model, wall_time
        )
        if telemetry.ttft_s <= 0 and first_token_t is not None:
            telemetry.ttft_s = round(first_token_t, 3)

        return "".join(content_parts).strip(), "".join(reasoning_parts).strip(), telemetry

    @staticmethod
    def _extract_json_block(text: str) -> str:
        """Extract clean JSON object from model output, unwrapping schema envelopes if needed."""
        text = text.strip()
        fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
        if fence:
            raw = fence.group(1).strip()
        else:
            start = text.find("{")
            end = text.rfind("}")
            raw = text[start : end + 1] if (start != -1 and end != -1 and end > start) else text
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "properties" in obj and isinstance(obj["properties"], dict):
                return json.dumps(obj["properties"], ensure_ascii=False)
        except json.JSONDecodeError:
            pass
        return raw

    def extract_page_structured(
        self,
        image_path: str | Path,
        doc_filename: str,
        page_number: int,
        total_pages: int,
        native_text_hint: str = "",
        *,
        index_max_dim: int | None = 1024,
    ) -> tuple[PageExtraction, OMLXTelemetry]:
        """
        Fast, zero-loss Visual-Delta extraction of a single PDF page image:
        - enable_thinking=False (0 wasted reasoning tokens during indexing)
        - Static flat template pinned in system prompt (cached across all pages by OMLX!)
        - 1024px in-memory image for fast indexing (full 1280/2048px images remain on disk for Q&A!)
        - Slim visual-delta output (~250-400 tok) when native PDF text already exists
        """
        data_url = self.encode_image_data_url(image_path, max_dim=index_max_dim)
        has_native = len(native_text_hint.strip()) >= 200
        sys_prompt = _PAGE_VISUAL_DELTA_SYSTEM_PROMPT if has_native else _PAGE_EXTRACT_SYSTEM_PROMPT

        hint_block = ""
        if native_text_hint.strip():
            trimmed = native_text_hint.strip()[:1200]
            hint_block = f"\n\nAuszug nativer Textlayer (vollstaendig bereits gespeichert):\n---\n{trimmed}\n---"

        mode_hint = (
            "Fokussiere dich NUR auf kurze Zusammenfassung (2 Saetze) + visuelle Elemente, Tabellen, Fussnoten & Querverweise."
            if has_native
            else "Kaum/kein nativer Textlayer — extrahiere ALLE sichtbaren Texte, Tabellen und visuellen Daten vollstaendig."
        )
        user_text = (
            f"Dokument: '{doc_filename}' | Seite {page_number}/{total_pages}.\n"
            f"{mode_hint}{hint_block}"
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]

        content, _reasoning, telemetry = self.chat_completion(
            messages, temperature=0.0, max_tokens=2048 if has_native else 4096, enable_thinking=False
        )
        json_str = self._extract_json_block(content)

        try:
            extraction = PageExtraction.model_validate_json(json_str)
            return extraction, telemetry
        except (ValidationError, json.JSONDecodeError) as first_err:
            repair_messages = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Repariere dieses fehlerhafte JSON exakt gemaess Format (Fehler: {first_err}). "
                        f"Antworte NUR mit gueltigem JSON:\n{content[:12000]}"
                    ),
                },
            ]
            repaired, _, t2 = self.chat_completion(
                repair_messages, temperature=0.0, max_tokens=3072, enable_thinking=False
            )
            extraction = PageExtraction.model_validate_json(self._extract_json_block(repaired))
            combined = OMLXTelemetry(
                model=telemetry.model,
                prompt_tokens=telemetry.prompt_tokens + t2.prompt_tokens,
                completion_tokens=telemetry.completion_tokens + t2.completion_tokens,
                total_tokens=telemetry.total_tokens + t2.total_tokens,
                cached_tokens=telemetry.cached_tokens + t2.cached_tokens,
                reasoning_tokens=0,
                ttft_s=telemetry.ttft_s,
                total_time_s=round(telemetry.total_time_s + t2.total_time_s, 3),
                wall_time_s=round(telemetry.wall_time_s + t2.wall_time_s, 3),
                prompt_tok_s=telemetry.prompt_tok_s,
                gen_tok_s=telemetry.gen_tok_s,
            )
            return extraction, combined

    def summarize_page_block(
        self,
        *,
        doc_filename: str,
        page_start: int,
        page_end: int,
        page_texts: list[tuple[int, str]],
    ) -> tuple[BlockSummary, OMLXTelemetry]:
        """Fast, lossless X-page context block synthesis for Level 2 Qdrant memory."""
        pages_blob = "\n\n".join(
            f"=== SEITE {pnum} ===\n{txt[:5000]}" for pnum, txt in page_texts
        )
        messages = [
            {"role": "system", "content": _BLOCK_SUMMARY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Dokument: '{doc_filename}' | Block: Seiten {page_start} bis {page_end}\n\n"
                    f"EXTRAHIERTE SEITENDATEN:\n{pages_blob}"
                ),
            },
        ]
        content, _, tel = self.chat_completion(
            messages, temperature=0.0, max_tokens=4096, enable_thinking=False
        )
        json_str = self._extract_json_block(content)
        try:
            block = BlockSummary.model_validate_json(json_str)
        except (ValidationError, json.JSONDecodeError) as err:
            repair_msgs = [
                {"role": "system", "content": _BLOCK_SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": f"Repariere JSON (Fehler: {err}):\n{content[:12000]}"},
            ]
            repaired, _, t2 = self.chat_completion(
                repair_msgs, temperature=0.0, max_tokens=4096, enable_thinking=False
            )
            block = BlockSummary.model_validate_json(self._extract_json_block(repaired))
            tel.total_tokens += t2.total_tokens
            tel.wall_time_s = round(tel.wall_time_s + t2.wall_time_s, 3)
        block.page_start = page_start
        block.page_end = page_end
        return block, tel

    def summarize_document(
        self,
        *,
        doc_filename: str,
        total_pages: int,
        block_texts: list[str],
    ) -> tuple[DocumentSummary, OMLXTelemetry]:
        """Fast whole-document Level 3 overview synthesized from all X-page context blocks."""
        blocks_blob = "\n\n---\n\n".join(block_texts)
        messages = [
            {"role": "system", "content": _DOC_SUMMARY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Dokument: '{doc_filename}' ({total_pages} Seiten)\n\n"
                    f"KONTEXTBLOECKE:\n{blocks_blob[:120000]}"
                ),
            },
        ]
        content, _, tel = self.chat_completion(
            messages, temperature=0.0, max_tokens=4096, enable_thinking=False
        )
        json_str = self._extract_json_block(content)
        try:
            doc_sum = DocumentSummary.model_validate_json(json_str)
        except (ValidationError, json.JSONDecodeError) as err:
            repair_msgs = [
                {"role": "system", "content": _DOC_SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": f"Repariere JSON (Fehler: {err}):\n{content[:12000]}"},
            ]
            repaired, _, t2 = self.chat_completion(
                repair_msgs, temperature=0.0, max_tokens=4096, enable_thinking=False
            )
            doc_sum = DocumentSummary.model_validate_json(self._extract_json_block(repaired))
            tel.total_tokens += t2.total_tokens
            tel.wall_time_s = round(tel.wall_time_s + t2.wall_time_s, 3)
        return doc_sum, tel
