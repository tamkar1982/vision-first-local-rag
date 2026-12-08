"""Rich CLI for 3-Level Qdrant Vision-First Long-Context RAG PoC."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .benchmark import run_full_benchmark
from .config import settings
from .engine import HybridVisionChatSession, VisionChatSession, VisionRAGEngine
from .ingest import VisionPDFIngestor
from .omlx_client import OMLXClient
from .qdrant_store import QdrantHierarchyStore
from .sample_pdf import create_sample_engineering_pdf
from .store import VisionRAGStore

app = typer.Typer(help="3-Ebenen Qdrant Vision-First RAG PoC fuer OMLX (Qwen4-35B-A3B)")
console = Console()


@app.command()
def status() -> None:
    """Zeigt OMLX-Serverstatus, Qdrant 3-Ebenen-Vektorzaehler und alle indizierten PDFs inklusive Audit."""
    client = OMLXClient()
    store = VisionRAGStore()
    qdrant = QdrantHierarchyStore()
    q_counts = qdrant.count_by_level()

    try:
        info = client.get_active_model_info()
        max_len = int(info.get("max_model_len") or 262144)
        est_std_pages = (max_len - settings.reserved_output_tokens) // settings.est_tokens_per_std_page
        est_hr_pages = (max_len - settings.reserved_output_tokens) // settings.est_tokens_per_hires_page
        console.print(
            Panel(
                f"[bold green]OMLX erreichbar:[/bold green] {settings.omlx_base_url}\n"
                f"[bold]Aktives Modell:[/bold] {info.get('id')} (Typ: {info.get('model_type')})\n"
                f"[bold]Konfiguriertes Kontextfenster:[/bold] {max_len:,} Tokens "
                f"(~{est_std_pages} S. @ 150 DPI / ~{est_hr_pages} S. @ 250 DPI im Full-Vision-Modus)\n"
                f"[bold]Qdrant Vektordatenbank:[/bold] {qdrant.backend_label}\n"
                f"[bold]Qdrant 3-Ebenen-Vektoren:[/bold] Pages={q_counts['page']} | "
                f"X-Seiten-Bloecke={q_counts['block']} (Blockgroesse={settings.block_size_pages} S.) | "
                f"Dokumente={q_counts['document']}\n"
                f"[bold]API-Key:[/bold] {settings.masked_api_key()}\n"
                f"[bold]Lokale SQLite-DB:[/bold] {settings.db_path}",
                title="Vision-First Qdrant RAG — Systemstatus",
            )
        )
    except Exception as exc:
        console.print(f"[bold red]OMLX nicht erreichbar:[/bold red] {exc}")

    docs = store.list_documents()
    if not docs:
        console.print("[yellow]Noch keine Dokumente indiziert. Starte mit 'vision-rag ingest <pfad.pdf>'.[/yellow]")
        return

    tbl = Table(title="Indizierte Dokumente (3-Ebenen Completeness Audit)")
    tbl.add_column("Doc-ID", style="cyan")
    tbl.add_column("Dateiname")
    tbl.add_column("Seiten (OK/Gesamt)", justify="right")
    tbl.add_column("X-Seiten-Bloecke", justify="right")
    tbl.add_column("Status")
    tbl.add_column("Modell")
    for d in docs:
        st_color = "green" if d["status"] == "complete" else "red"
        tbl.add_row(
            d["doc_id"],
            d["filename"],
            f"{d['extracted_pages'] or 0}/{d['total_pages']}",
            str(d.get("block_count") or 0),
            f"[{st_color}]{d['status']}[/{st_color}]",
            d["extraction_model"],
        )
    console.print(tbl)


@app.command("create-sample")
def create_sample(
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Optionaler Zielpfad fuer das Demo-PDF"),
) -> None:
    """Erstellt das synthetische 8-seitige deutsche Engineering-Test-PDF."""
    out = create_sample_engineering_pdf(output)
    console.print(f"[bold green]Test-PDF erstellt:[/bold green] {out}")


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="Pfad zu einer PDF-Datei oder einem Ordner mit PDFs"),
    force: bool = typer.Option(False, "--force", "-f", help="Erzwingt vollstaendiges Neu-Einlesen aller Seiten"),
    block_size: Optional[int] = typer.Option(None, "--block-size", "-b", help="Seiten pro Qdrant-Kontextblock (Default aus .env)"),
    workers: int = typer.Option(6, "--workers", "-j", help="Anzahl paralleler VLM-Worker gegen OMLX (Default: 6)"),
    smart_routing: bool = typer.Option(True, "--smart-routing/--no-smart-routing", help="Reine Fliesstext-Seiten schnell lokal indexieren (Bilder bleiben fuer Q&A erhalten)"),
    rebuild_blocks: bool = typer.Option(False, "--rebuild-blocks", help="Erzeugt X-Seiten-Bloecke & Qdrant-Vektoren neu (ohne Seiten neu zu rendern)"),
) -> None:
    """Liest PDFs verlustfrei in alle 3 Qdrant-Ebenen (Seite + X-Seiten-Block + Dokument) ein."""
    pdfs = [path] if path.is_file() else sorted(path.glob("*.pdf"))
    if not pdfs:
        console.print(f"[bold red]Keine PDF-Dateien gefunden unter:[/bold red] {path}")
        raise typer.Exit(1)

    ingestor = VisionPDFIngestor()
    for pdf in pdfs:
        console.print(f"\n[bold cyan]3-Ebenen-Ingestion startet ({workers} Worker, smart_routing={smart_routing}):[/bold cyan] {pdf.name}")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as prog:
            task_id = prog.add_task("Initialisiere...", total=1)

            def _cb(cur: int, tot: int, msg: str) -> None:
                prog.update(task_id, total=max(tot, 1), completed=cur, description=msg)

            res = ingestor.ingest_pdf(
                pdf,
                force=force,
                block_size=block_size,
                rebuild_blocks=rebuild_blocks,
                workers=workers,
                smart_routing=smart_routing,
                progress_cb=_cb,
            )

        if res.get("skipped"):
            console.print(f"[yellow]Uebersprungen ({res['reason']}):[/yellow] {res['doc_id']} | Qdrant: {res.get('qdrant_counts')}")
        else:
            audit = res["audit"]
            ok = audit["completeness_passed"]
            color = "green" if ok else "red"
            qc = audit["qdrant_counts"]
            console.print(
                Panel(
                    f"[bold]Doc-ID:[/bold] {res['doc_id']}\n"
                    f"[bold]Ebene 1 (Seiten):[/bold] {audit['pages_extracted_ok']} / {audit['total_pdf_pages']} "
                    f"(VLM: {audit.get('vlm_routed_pages', 0)} | Fast-Prose: {audit.get('fast_prose_pages', 0)})\n"
                    f"[bold]Ebene 2 (X-Seiten-Bloecke, je {audit['block_size_pages']} S.):[/bold] {audit['blocks_created']} Bloecke\n"
                    f"[bold]Ebene 3 (Dokument-Uebersicht):[/bold] {'erstellt' if audit['document_summary_created'] else 'fehlt'}\n"
                    f"[bold]Qdrant synchronisiert:[/bold] Pages={qc['page']} | Blocks={qc['block']} | Doc={qc['document']}\n"
                    f"[bold]Tokens / Zeit:[/bold] {audit['total_extraction_tokens']:,} Tokens in {audit['total_extraction_time_s']} s\n"
                    f"[bold]Completeness Audit:[/bold] [{color}]{'BESTANDEN (100% auf allen 3 Ebenen)' if ok else 'UNVOLLSTAENDIG'}[/{color}]",
                    title=f"Audit — {pdf.name}",
                )
            )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Frage an die indizierten PDF-Dokumente"),
    mode: Literal["hybrid_vision", "full_vision", "text_chunk_baseline"] = typer.Option(
        "hybrid_vision", "--mode", "-m", help="Retrieval-Modus"
    ),
    doc: Optional[str] = typer.Option(None, "--doc", "-d", help="Optional auf eine Doc-ID einschraenken"),
    top_k: int = typer.Option(4, "--top-k", "-k", help="Anzahl Seed-Treffer im Hybrid-Modus"),
    window: int = typer.Option(1, "--window", "-w", help="Nachbarseiten-Radius (p-w .. p+w)"),
    max_pages: int = typer.Option(6, "--max-pages", help="Max. Anzahl geladener Seitenbilder im Hybrid-Modus"),
    hires: bool = typer.Option(False, "--hires", help="Erzwingt High-Res-Bilder fuer alle geladenen Seiten"),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Live Token-Streaming im Terminal"),
) -> None:
    """Stellt eine Frage inklusive Live-Streaming, Qdrant-Kontextbloecken, Telemetrie & Verifikation."""
    engine = VisionRAGEngine()
    doc_ids = [doc] if doc else None

    if stream:
        console.print(f"[bold cyan]Antwort ({mode}):[/bold cyan]\n")
        state = {"started": False}

        def _on_reasoning(_tok: str) -> None:
            if not state["started"]:
                state["started"] = True
                console.print("[dim](Qwen4 denkt nach...)[/dim]", end="\r")

        def _on_token(tok: str) -> None:
            if state["started"]:
                console.print(" " * 30, end="\r")
                state["started"] = False
            console.print(tok, end="", markup=False, highlight=False)

        res = engine.ask(
            question,
            mode=mode,
            doc_ids=doc_ids,
            top_k=top_k,
            window_radius=window,
            max_vision_pages=max_pages,
            force_hires=hires,
            stream=True,
            on_token=_on_token,
            on_reasoning=_on_reasoning,
        )
        console.print("\n")
    else:
        res = engine.ask(
            question,
            mode=mode,
            doc_ids=doc_ids,
            top_k=top_k,
            window_radius=window,
            max_vision_pages=max_pages,
            force_hires=hires,
            stream=False,
        )
        console.print(Panel(res.answer, title=f"Antwort ({res.mode})", border_style="cyan"))

    pages_str = ", ".join(f"{p.filename} S.{p.page_number} ({p.reason}/{p.resolution})" for p in res.selected_pages)
    mems_str = ", ".join(f"{m.level} S.{m.page_start}-{m.page_end} ({m.score})" for m in res.context_memories) or "keine"
    tel = res.telemetry
    ver = res.verification
    ver_color = "green" if ver.passed else "yellow"

    console.print(
        Panel(
            f"[bold]Qdrant-Kontextgedaechtnis:[/bold] {mems_str}\n"
            f"[bold]Geladene Seitenbilder ({len(res.selected_pages)}):[/bold] {pages_str}\n"
            f"[bold]OMLX Telemetrie:[/bold] Prompt={tel.prompt_tokens:,} | Cached={tel.cached_tokens:,} ({tel.cache_hit_ratio*100:.1f}%) | "
            f"TTFT={tel.ttft_s:.2f}s | Wall={tel.wall_time_s:.2f}s | Gen={tel.gen_tok_s:.1f} tok/s\n"
            f"[bold]Deterministische Pruefung:[/bold] [{ver_color}]{'PASS' if ver.passed else 'HINWEIS'}[/{ver_color}] | "
            f"Zitate OK: {', '.join(ver.valid_citations) or 'keine'} | "
            f"Zahlen geprueft: {len(ver.verified_numbers)}/{len(ver.checked_numbers)} verifiziert"
            + (f"\n[yellow]Hinweise:[/yellow] {' | '.join(ver.notes)}" if ver.notes else ""),
            title="Telemetrie & Verifikation",
        )
    )


@app.command()
def chat(
    doc: Optional[str] = typer.Option(None, "--doc", "-d", help="Doc-ID fuer die Chat-Session"),
    mode: Literal["hybrid_vision", "full_vision"] = typer.Option(
        "hybrid_vision", "--mode", "-m", help="hybrid_vision (Append-Only KV-Cache fuer 100-10k Seiten) oder full_vision"
    ),
    max_pages: int = typer.Option(5, "--max-pages", help="Max. initiale Seitenbilder im Hybrid-Chat"),
    hires: bool = typer.Option(False, "--hires", help="Alle Seiten in High-Res laden"),
) -> None:
    """Interaktiver Multi-Turn-Chat mit Live-Streaming & Append-Only OMLX KV-Cache."""
    engine = VisionRAGEngine()
    doc_ids = [doc] if doc else None

    if mode == "full_vision":
        session = VisionChatSession(engine, doc_ids=doc_ids, force_hires=hires)
        b = session.budget_info
        intro = (
            f"[bold green]Full-Vision Chat bereit![/bold green] Geladene Seiten: {b['loaded_pages']}/{b['total_corpus_pages']} "
            f"(~{b['estimated_prompt_tokens']:,} von {b['available_context_budget']:,} Tokens Budget)."
        )
    else:
        session = HybridVisionChatSession(
            engine, doc_ids=doc_ids, max_vision_pages=max_pages, force_hires=hires
        )
        intro = (
            f"[bold green]Append-Only Hybrid-Vision Chat bereit![/bold green] (max. {max_pages} Startbilder + "
            "Qdrant 3-Ebenen-Kontext; Folgefragen nutzen automatisch den OMLX KV-Cache!)"
        )

    console.print(Panel(f"{intro}\nTippe 'exit' zum Beenden.", title="Multi-Turn Vision Chat (Streaming + KV-Cache)"))
    while True:
        q = console.input("\n[bold cyan]Du > [/bold cyan]").strip()
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        console.print("[bold green]Qwen4 > [/bold green]", end="")
        res = session.ask(
            q,
            stream=True,
            on_token=lambda tok: console.print(tok, end="", markup=False, highlight=False),
        )
        tel = res.telemetry
        ver = res.verification
        console.print(
            f"\n[dim]TTFT: {tel.ttft_s:.2f}s | Wall: {tel.wall_time_s:.2f}s | "
            f"Prompt: {tel.prompt_tokens:,} | Cached: {tel.cached_tokens:,} ({tel.cache_hit_ratio*100:.1f}%) | "
            f"Gen: {tel.gen_tok_s:.1f} tok/s | Check: {'PASS' if ver.passed else 'HINWEIS'} "
            f"({len(ver.verified_numbers)}/{len(ver.checked_numbers)} Zahlen)[/dim]"
        )


@app.command()
def benchmark(
    pdf: Optional[Path] = typer.Option(None, "--pdf", help="Optional eigenes PDF (sonst Demo-PDF)"),
    force: bool = typer.Option(False, "--force", "-f", help="Komplette Neu-Ingestion vor dem Benchmark"),
    rebuild_blocks: bool = typer.Option(False, "--rebuild-blocks", help="X-Seiten-Bloecke & Qdrant neu aufbauen"),
    max_pages: int = typer.Option(4, "--max-pages", help="Max. Seitenbilder im Hybrid-Qdrant-Modus"),
) -> None:
    """Fuehrt den 3-Modi-Benchmark (Text-RAG vs 3-Ebenen-Qdrant-Vision vs Full-Vision KV-Cache) aus."""
    console.print("[bold cyan]Starte 3-Ebenen-Qdrant-Benchmark gegen OMLX...[/bold cyan]")
    report = run_full_benchmark(
        pdf_path=pdf,
        force_reingest=force,
        rebuild_blocks=rebuild_blocks,
        hybrid_max_pages=max_pages,
    )

    tbl = Table(title="Benchmark-Ergebnis (6 Testfragen inkl. Gesamtueberblick)")
    tbl.add_column("Modus", style="cyan")
    tbl.add_column("Fakten-Recall", justify="right")
    tbl.add_column("Ø Seiten", justify="right")
    tbl.add_column("Ø TTFT (s)", justify="right")
    tbl.add_column("Ø Wall (s)", justify="right")
    tbl.add_column("Ø Prompt Tok", justify="right")
    tbl.add_column("Ø Cached Tok", justify="right")

    for mode, s in report["summary"].items():
        tbl.add_row(
            mode,
            f"[bold]{s['avg_fact_recall']*100:.1f} %[/bold]",
            f"{s['avg_vision_pages']:.1f}",
            f"{s['avg_ttft_s']:.2f}",
            f"{s['avg_wall_time_s']:.2f}",
            f"{s['avg_prompt_tokens']:.0f}",
            f"{s['avg_cached_tokens']:.0f}",
        )
    console.print(tbl)
    console.print(f"\n[green]Markdown-Report:[/green] {report['md_report_path']}")
    console.print(f"[green]JSON-Report:[/green] {report['json_report_path']}")


if __name__ == "__main__":
    app()
