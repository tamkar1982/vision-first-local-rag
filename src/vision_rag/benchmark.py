"""Automated 3-mode benchmark: Text-Chunk Baseline vs. 3-Level Qdrant Vision RAG (strict image cap) vs. Full Vision KV-Cache."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import settings
from .engine import VisionChatSession, VisionRAGEngine
from .ingest import VisionPDFIngestor
from .sample_pdf import create_sample_engineering_pdf


BENCHMARK_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "Q1_visual_chart_curve",
        "category": "Diagramm / Kennlinie (nur visuell)",
        "question": (
            "Bei welcher Zelltemperatur erreicht der BPT-4000 seine maximale Ladeleistung (in kW), "
            "auf welchen Wert faellt sie beim thermischen Derating ab, und bei welcher Temperatur erfolgt die Notabschaltung?"
        ),
        "expected_markers": ["28", "420", "42", "265", "58"],
        "expected_pages": [3],
    },
    {
        "id": "Q2_color_status_matrix",
        "category": "Farbcodierte Ampel-Pruefmatrix (nur visuell)",
        "question": (
            "Welcher Pruefpunkt in der Abnahme-Pruefmatrix hat den roten Status (Nicht bestanden), "
            "welche Pruefpunkte haben gelben Status (Bedingt/Nachpruefung), und welche Auflage steht im Freigabe-Stempel?"
        ),
        "expected_markers": ["T-04", "T-03", "T-06", "15.01.2027"],
        "expected_pages": [5, 8],
    },
    {
        "id": "Q3_tiny_footnote_derating",
        "category": "Kleingedruckte Fussnote & Querverweis",
        "question": (
            "Welche Ausnahmeregelung gilt beim BPT-4000 ab 38 Grad Celsius Umgebungstemperatur fuer "
            "Dauerleistung und Kalibrierintervall, und wie lange muessen Audit-Logs laut Cybersecurity-Kapitel gespeichert werden?"
        ),
        "expected_markers": ["15", "340", "90", "7"],
        "expected_pages": [4, 6],
    },
    {
        "id": "Q4_visual_barchart",
        "category": "Balkendiagramm (nur visuell)",
        "question": (
            "Welches Kuehlprofil verbraucht laut Abbildung 2 am meisten Energie (kWh/Zyklus), "
            "welches am wenigsten, und welches Profil erreicht die geringste Temperaturspreizung Delta-T?"
        ),
        "expected_markers": ["Boost", "34,6", "Eco", "14,2", "1,9"],
        "expected_pages": [7],
    },
    {
        "id": "Q5_architecture_and_budget",
        "category": "Blockdiagramm + Stueckliste (Cross-Page)",
        "question": (
            "Wie sind Zone B (VLAN 10) und Zone C (VLAN 20) technisch getrennt, "
            "und wie hoch ist das gesamte Projektbudget netto inklusive der Kosten fuer den lokalen KI-Auswertungsknoten?"
        ),
        "expected_markers": ["Datendiode", "284.500", "9.500"],
        "expected_pages": [2, 8],
    },
    {
        "id": "Q6_global_executive_overview",
        "category": "Gesamtueberblick ueber alle 8 Seiten (Qdrant 3-Ebenen-Test)",
        "question": (
            "Erstelle eine kompakte Management-Zusammenfassung ueber das gesamte Dokument: "
            "Was sind die wichtigsten offenen Risiken/Auflagen vor Serienbetrieb (inkl. EMV-Frist, Derating-Grenze und "
            "Cybersecurity-Norm), welches Kuehlprofil ist fuer Grenztests vorgeschrieben, und wie hoch ist das Gesamtbudget?"
        ),
        "expected_markers": ["T-04", "15.01.2027", "38", "21434", "Boost", "284.500"],
        "expected_pages": [1, 4, 5, 6, 7, 8],
    },
]


def _score_markers(answer: str, expected_markers: list[str]) -> dict[str, Any]:
    norm_ans = answer.lower().replace(" ", "")
    hits: list[str] = []
    misses: list[str] = []
    for m in expected_markers:
        candidates = {m.lower(), m.lower().replace(",", "."), m.lower().replace(".", ",")}
        if any(c.replace(" ", "") in norm_ans for c in candidates):
            hits.append(m)
        else:
            misses.append(m)
    return {
        "matched": hits,
        "missed": misses,
        "recall": round(len(hits) / max(len(expected_markers), 1), 3),
    }


def run_full_benchmark(
    pdf_path: Path | None = None,
    *,
    force_reingest: bool = False,
    rebuild_blocks: bool = False,
    hybrid_max_pages: int = 4,
    progress_cb=None,
) -> dict[str, Any]:
    """
    Run 3-level Qdrant ingestion + all 3 modes:
    - text_chunk_baseline
    - hybrid_vision (capped to `hybrid_max_pages` images + Qdrant X-page blocks & doc summary!)
    - full_vision_session (all pages pinned in OMLX KV-Cache)
    """
    target_pdf = pdf_path or create_sample_engineering_pdf()
    ingestor = VisionPDFIngestor()
    ingest_res = ingestor.ingest_pdf(
        target_pdf, force=force_reingest, rebuild_blocks=rebuild_blocks, progress_cb=progress_cb
    )
    doc_id = ingest_res["doc_id"]

    engine = VisionRAGEngine(
        store=ingestor.store,
        qdrant=ingestor.qdrant,
        client=ingestor.client,
        embedder=ingestor.embedder,
    )
    model_info = engine.client.get_active_model_info()
    qdrant_counts = ingestor.qdrant.count_by_level(doc_id)

    results_by_mode: dict[str, list[dict[str, Any]]] = {
        "text_chunk_baseline": [],
        "hybrid_vision": [],
        "full_vision_session": [],
    }

    # 1. Text-Chunk Baseline & 2. Hierarchical Qdrant Vision RAG (strict image cap!)
    for mode in ("text_chunk_baseline", "hybrid_vision"):
        for q in BENCHMARK_QUESTIONS:
            res = engine.ask(
                q["question"],
                mode=mode,  # type: ignore[arg-type]
                doc_ids=[doc_id],
                top_k=3,
                window_radius=1,
                max_vision_pages=hybrid_max_pages,
            )
            score = _score_markers(res.answer, q["expected_markers"])
            results_by_mode[mode].append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "score": score,
                    "selected_pages": [p.page_number for p in res.selected_pages],
                    "context_memories": [
                        f"{m.level}:S.{m.page_start}-{m.page_end}" for m in res.context_memories
                    ],
                    "telemetry": res.telemetry.model_dump(),
                    "verification": res.verification.model_dump(),
                    "answer": res.answer,
                }
            )

    # 3. Full Long-Context Vision Multi-Turn Session (Cold Q1 vs Warm KV-Cache Q2..Q6)
    session = VisionChatSession(engine, doc_ids=[doc_id])
    for q in BENCHMARK_QUESTIONS:
        res = session.ask(q["question"])
        score = _score_markers(res.answer, q["expected_markers"])
        results_by_mode["full_vision_session"].append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "score": score,
                "selected_pages": [p.page_number for p in res.selected_pages],
                "context_memories": [],
                "telemetry": res.telemetry.model_dump(),
                "verification": res.verification.model_dump(),
                "answer": res.answer,
            }
        )

    summary: dict[str, dict[str, Any]] = {}
    for mode, items in results_by_mode.items():
        summary[mode] = {
            "avg_fact_recall": round(sum(i["score"]["recall"] for i in items) / len(items), 3),
            "avg_ttft_s": round(sum(i["telemetry"]["ttft_s"] for i in items) / len(items), 3),
            "avg_wall_time_s": round(sum(i["telemetry"]["wall_time_s"] for i in items) / len(items), 3),
            "avg_prompt_tokens": round(sum(i["telemetry"]["prompt_tokens"] for i in items) / len(items), 1),
            "avg_cached_tokens": round(sum(i["telemetry"]["cached_tokens"] for i in items) / len(items), 1),
            "avg_gen_tok_s": round(sum(i["telemetry"]["gen_tok_s"] for i in items) / len(items), 1),
            "avg_vision_pages": round(sum(len(i["selected_pages"]) for i in items) / len(items), 1),
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pdf": str(target_pdf),
        "doc_id": doc_id,
        "omlx_model": model_info,
        "qdrant_counts": qdrant_counts,
        "hybrid_max_pages": hybrid_max_pages,
        "ingest": ingest_res,
        "summary": summary,
        "details": results_by_mode,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = settings.benchmark_dir / f"benchmark_{ts}.json"
    md_path = settings.benchmark_dir / f"benchmark_{ts}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    report["json_report_path"] = str(json_path)
    report["md_report_path"] = str(md_path)
    return report


def _render_markdown_report(report: dict[str, Any]) -> str:
    qc = report.get("qdrant_counts", {})
    lines = [
        "# 3-Ebenen Qdrant Vision-RAG Benchmark Report (OMLX + Qwen4-35B-A3B)",
        "",
        f"- **Zeitpunkt:** {report['generated_at']}",
        f"- **Dokument:** `{Path(report['pdf']).name}` (`{report['doc_id']}`)",
        f"- **Modell:** `{report['omlx_model'].get('id')}` (`max_model_len`: {report['omlx_model'].get('max_model_len')})",
        f"- **Qdrant 3-Ebenen-Vektoren:** Pages={qc.get('page', 0)} | X-Seiten-Bloecke={qc.get('block', 0)} | Dokument={qc.get('document', 0)}",
        f"- **Hybrid-Bildlimit (`max_vision_pages`):** max. {report.get('hybrid_max_pages')} Seitenbilder pro Frage",
        "",
        "## Gesamtergebnis nach Modus (6 Testfragen inkl. Gesamtueberblick)",
        "",
        "| Modus | Fakten-Recall | Ø Seiten | Ø TTFT (s) | Ø Wall (s) | Ø Prompt-Tok | Ø Cached-Tok | Ø Gen tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, s in report["summary"].items():
        lines.append(
            f"| `{mode}` | **{s['avg_fact_recall']*100:.1f} %** | {s['avg_vision_pages']:.1f} | "
            f"{s['avg_ttft_s']:.2f} | {s['avg_wall_time_s']:.2f} | {s['avg_prompt_tokens']:.0f} | "
            f"{s['avg_cached_tokens']:.0f} | {s['avg_gen_tok_s']:.1f} |"
        )

    lines.extend(["", "## Detailergebnisse je Frage", ""])
    for idx, q in enumerate(BENCHMARK_QUESTIONS):
        lines.append(f"### {q['id']} — {q['category']}")
        lines.append(f"> {q['question']}")
        lines.append("")
        lines.append("| Modus | Recall | Treffer | Verpasst | Bild-Seiten | Qdrant-Bloecke | TTFT (s) | Prompt / Cached |")
        lines.append("|---|---:|---|---|---|---|---|---|")
        for mode in ("text_chunk_baseline", "hybrid_vision", "full_vision_session"):
            item = report["details"][mode][idx]
            sc = item["score"]
            tel = item["telemetry"]
            mems = ", ".join(item.get("context_memories") or []) or "–"
            lines.append(
                f"| `{mode}` | {sc['recall']*100:.0f} % | {', '.join(sc['matched']) or '–'} | "
                f"{', '.join(sc['missed']) or '–'} | {item['selected_pages']} | {mems} | "
                f"{tel['ttft_s']:.2f} | {tel['prompt_tokens']} / {tel['cached_tokens']} |"
            )
        lines.append("")
    return "\n".join(lines)
