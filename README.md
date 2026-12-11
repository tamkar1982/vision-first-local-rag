# Vision-First Local RAG (3-Level Qdrant + OMLX / Qwen4-35B-A3B)

![Architektur & Benchmark-Übersicht](docs/vision_rag_architektur.jpg)

Ein vollständig lokales, datensouveränes **Vision-First RAG-System**, das PDF-Seiten **als echte Bilder** versteht statt nur Text zu extrahieren — entwickelt für **OMLX** auf Apple Silicon (getestet auf Mac Studio M5 Ultra, 96 GB Unified Memory, mit `Qwen4-35B-A3B-oQ4e-mtp`) und jede OpenAI-kompatible lokale VLM-API.

Es kombiniert **Dual-Resolution-Seitenbilder**, **konservatives Smart Page Routing**, eine **3-Ebenen-Qdrant-Vektordatenbank**, **Append-Only OMLX KV-Caching**, **Live-Token-Streaming** und eine **deterministische Python-Verifikation** — komplett ohne Cloud-APIs.

---

## Warum Vision-First statt klassischem Text-RAG?

Klassische PDF-Parser verlieren in technischen Dokumenten regelmäßig entscheidende Informationen:
- **Kennlinien, Balken-/Liniendiagramme, Schaltpläne und Fotos**
- **Farbcodierte Ampel-Statusmatrizen** (Grün / Gelb / Rot ohne Statustext)
- **Winzige 6–7pt-Fußnoten**, Stempel, Auflagen und komplexe mehrspaltige Tabellen

Statt Text mühsam aus Layouts zu retten, rendert dieses System jede PDF-Seite verlustfrei als Bild (kombiniert mit dem nativen Text-Layer als exaktem Zahlen-/ID-Anker) und nutzt ein **3-Ebenen-Gedächtnis in Qdrant**, sodass pro Frage nur **4–5 Seitenbilder (~22k Tokens)** geladen werden müssen — selbst bei Handbüchern mit **356+ Seiten**.

---

## Architektur im Überblick

1. **Smart Ingestion (`ingest.py`) — Kein Datenverlust:**
   - **3-Stufen-Bildauflösung (`PyMuPDF`):** Schnelles `1024 px`-Scan-Bild für die VLM-Indizierung; für Q&A liegen Standard- (`1280 px`) und High-Res-Seitenbilder (`2048 px`) verlustfrei auf Disk (dichte Diagramm-/Tabellen-Seiten werden im Q&A automatisch in High-Res geladen).
   - **Template-Aware Smart Page Routing (`--smart-routing`):** Erkennt automatisch wiederkehrende Seiten-Templates (Header-/Footer-Balken, Rahmenlinien). Reine Textseiten ohne Abbildungen, Tabellen oder Kleinst-Fußnoten (`< 7,8pt`) werden lokal aus dem verlustfreien Text-Layer indiziert (~45 % weniger Index-Tokens; Seitenbilder bleiben für Q&A trotzdem vollständig erhalten). Jede Seite mit Grafiken, Tabellen, Callout-Boxen oder Kleingedrucktem geht direkt an das VLM (`enable_thinking=False` + gecachtes System-Schema).
   - **Automatische Blockgröße & Druckseiten-Offset:** Wählt die Blockgröße dynamisch nach Dokumentlänge (`4 / 10 / 12` Seiten) und erkennt den Versatz zwischen PDF-Seite und gedruckter Seitenzahl (z. B. `+13` im NASA-Handbuch) für präzises Querverweis-Following.
   - **Resumable & Audited:** SHA-256-Deduplizierung, seitenweises Checkpoint-Speichern in SQLite und striktes 3-Ebenen-Completeness-Audit.

2. **3-Ebenen-Qdrant-Vektordatenbank (`qdrant_store.py`, `retriever.py`):**
   - **Ebene 1 (`page`):** Einzelseiten-Vektoren + SQLite FTS5 (BM25) fusioniert via **Reciprocal Rank Fusion (RRF)**, plus automatisches **Nachbarseiten-Windowing (`p±1`)** und **Querverweis-Expansion**.
   - **Ebene 2 (`block`):** Verlustfreie **X-Seiten-Kontextblöcke** (z. B. alle 4 oder 10 Seiten) für übergreifende Zusammenhänge ohne 1M-Kontextzwang.
   - **Ebene 3 (`document`):** Gesamt-Dokumentübersicht & Inhaltskarte.
   - Läuft out-of-the-box **lokal embedded** (`data/qdrant_storage`) oder per `QDRANT_URL=http://localhost:6333` gegen einen Docker-Qdrant-Server.

3. **OMLX KV-Cache, Streaming & Deterministische Prüfung (`engine.py`, `verifier.py`):**
   - **Append-Only `HybridVisionChatSession`:** Hält bereits geladene Qdrant-Blöcke und Seitenbilder byte-identisch im OMLX Paged SSD KV-Cache und hängt bei Themenwechseln nur neu benötigte Seiten hinten an (**bis zu 99,9 % Cache-Hit** auf Folgefragen).
   - **Live-Token-Streaming:** Sofortige Ausgabe in CLI und Streamlit-UI inkl. vollständiger OMLX-Telemetrie (`TTFT`, `cached_tokens`, `gen_tok_s`).
   - **Deterministischer Verifier:** Prüft zitierte Seitenzahlen (`S. X`) und genannte Kennzahlen nachgelagert per Python gegen die geladenen Quellseiten.

---

## Welchen Modus wann nutzen?

Das System unterstützt bewusst **beide Vision-Architekturen**, da klassisches Top-K-Retrieval und Long-Context unterschiedliche Stärken haben:

| Modus | Ideal für | Warum? |
|---|---|---|
| **`Full Long-Context Vision`** (`full_vision`) | Dokumente bis **~80–100 Seiten** sowie **„Extrahiere ALLE …“**- / Gesamtdokument-Fragen | Lädt **alle Seitenbilder gleichzeitig** ins Kontextfenster (z. B. 46 Seiten ≈ 76k Tokens → `12/12` Kapitel-Elemente ohne Retrieval-Verlust). Ab Turn 2 liegen alle Bilder im OMLX-KV-Cache → Folgefragen in Sekunden. |
| **`Hybrid Vision (3-Ebenen Qdrant)`** (`hybrid_vision`) | Große Handbücher (**100–1.000+ Seiten**) und **gezielte Detail-/Nachschlagefragen** | Hält den Prompt konstant schlank (~20–30k Tokens für 4–6 gezielte Seitenbilder + Ebene-2-Kontextblöcke). Append-Only KV-Cache liefert bis zu **99,9 % Cache-Hit** über Themenwechsel hinweg. |
| **`Text-Chunk Baseline`** (`text_chunk_baseline`) | Benchmark-Vergleich & reine Volltext-Checks | Dient als kontrollierte Vergleichsbasis, um den Qualitätsgewinn gegenüber klassischem Text-RAG messbar zu machen. |

> **Praxis-Tipp:** Bei Sammel-Aufgaben wie *„Extrahiere alle Anekdoten / Risiken / Prüfpunkte aus dem gesamten Dokument“* stößt jedes Top-K-RAG an ein mathematisches Limit, wenn 10+ Treffer über ebenso viele Kapitel verstreut sind und nur 4–6 Seiten geladen werden. Bis ~100 Seiten liefert `Full Long-Context Vision` hier 100 % Vollständigkeit.

---

## Echte Messwerte (Mac Studio M5 Ultra 96 GB · OMLX v0.8.5 · `Qwen4-35B-A3B-oQ4e-mtp`)

### 1. Praxis-Benchmark (8-seitiges Engineering-Prüfdossier mit Diagrammen, Ampelmatrix & 7pt-Fußnote)

| Modus | Fakten-Recall (6 Fragen) | Ø Seitenbilder | Ø TTFT | Ø Prompt / Cached Tokens | Ø Gen Speed |
|---|---:|---:|---:|---:|---:|
| Klassisches Text-Chunk RAG (`text_chunk_baseline`) | **48,9 %** | 3,0 (Text) | 0,08 s | 1.019 / 855 | 212,8 tok/s |
| **3-Ebenen Qdrant Vision RAG** (`hybrid_vision`, max. 4 Bilder) | **100,0 %** | **4,0** | 3,81 s | 28.771 / 194 | 209,4 tok/s |
| **Full Vision + OMLX KV-Cache** (`full_vision_session`) | **100,0 %** | 8,0 | **0,99 s** | 24.877 / **19.992** | 214,5 tok/s |

*(Bei der rein farbcodierten Ampel-Prüfmatrix erreichte Text-RAG **0 %**, beim Balkendiagramm **20 %** und bei der Gesamtüberblicks-Frage Q6 **33 %** — Vision-RAG erreichte in allen Kategorien **100 %**.)*

### 2. Skalierungstest: Vollständiges 356-Seiten NASA Systems Engineering Handbook (Rev 2)

- **Ingestion (`--smart-routing --block-size 10 --workers 6`):** **19,2 Minuten** Wall-Clock für alle **356 / 356 Seiten** (`186` VLM-Seiten + `170` Fast-Prose-Seiten, `36` 10-Seiten-Blöcke, `1` Dokument-Übersicht, **0 Fehler**, 100 % Audit bestanden).
- **Live 3-Turn-Session (mit Streaming & Append-Only KV-Cache):**
  - **Turn 1** *(TRL 6–9, Fig. G.4-1, S. 264)*: `23.687` Prompt-Tokens · `10,21 s` gesamt · `225 tok/s` · Verifier **PASS**
  - **Turn 2** *(Glossar & Appendix G, +3 Seiten)*: `38.481` Tokens · **`23.683` gecacht (99,98 % von Turn 1!)** · `11,68 s` · Verifier **PASS**
  - **Turn 3** *(Kapitelsprung 240 S. zurück auf Fig. 2.1-1, +3 Seiten)*: `54.888` Tokens · **`38.477` gecacht (99,99 % von Turn 1+2!)** · `12,96 s` · Verifier **PASS**

---

## Projektstruktur

```text
vision_rag_poc/
├── docs/
│   └── vision_rag_architektur.jpg   # Architektur- & Benchmark-Grafik
├── src/vision_rag/
│   ├── config.py                    # Typisierte .env-Konfiguration
│   ├── schemas.py                   # Pydantic-Schemas (Ebene 1/2/3 + Telemetrie)
│   ├── omlx_client.py               # OMLX Client (Vision, Streaming, Thinking-Toggle)
│   ├── embeddings.py                # Lokales ONNX-Embedding (jina-embeddings-v2-base-de)
│   ├── qdrant_store.py              # 3-Ebenen-Qdrant-Store (embedded oder Server)
│   ├── store.py                     # SQLite (Metadaten, FTS5 BM25, Audits, Logs)
│   ├── ingest.py                    # Parallele Ingestion + Smart Routing + Offset-Check
│   ├── retriever.py                 # Hybrid RRF + Windowing + Querverweise
│   ├── verifier.py                  # Deterministische Zitat- & Zahlenprüfung
│   ├── engine.py                    # VisionRAGEngine + HybridVisionChatSession
│   ├── sample_pdf.py                # Generator für das synthetische 8-Seiten Demo-PDF
│   ├── benchmark.py                 # Automatisierter 3-Modi-Benchmark
│   ├── cli.py                       # Typer + Rich CLI (inkl. Live-Streaming)
│   └── app.py                       # Interaktive Streamlit Web-UI mit Seitenbild-Vorschau
├── start.bat                        # 1-Klick-Start der Streamlit Web-UI (Windows)
├── start.ps1                        # PowerShell-Launcher (UI, ingest, chat, status, benchmark)
├── start.sh                         # Bash-Launcher für macOS / Linux (z. B. Mac Studio)
├── .env.example                     # Vorlage für eigene lokale Konfiguration
├── .gitignore                       # Schützt .env, DBs, PDFs & Cache vor Git-Commits
└── pyproject.toml                   # uv / Python 3.12+ Projektdefinition
```

---

## Schnellstart (1-Klick-Startskripte für Windows & macOS)

Voraussetzungen: **Python 3.11+**, [**uv**](https://docs.astral.sh/uv/) und eine laufende lokale OMLX- oder OpenAI-kompatible Vision-API.

1. Lokale Konfiguration anlegen (`.env` wird von Git ignoriert):
   ```bash
   cp .env.example .env
   # -> OMLX_BASE_URL, OMLX_API_KEY und OMLX_MODEL in .env eintragen
   ```
2. **Direkt starten:**
   - **Windows (Doppelklick):** `start.bat` startet automatisch die interaktive Web-UI (`http://localhost:8501`).
   - **Windows (PowerShell):**
     ```powershell
     .\start.ps1                          # Streamlit Web-UI (Standard)
     .\start.ps1 status                   # OMLX-Verbindung & Qdrant-Audit pruefen
     .\start.ps1 ingest "pfad\datei.pdf"  # PDF verlustfrei in 3 Ebenen einlesen
     .\start.ps1 chat                     # Multi-Turn Hybrid-Vision-Chat (KV-Cache)
     .\start.ps1 benchmark                # 3-Modi-Benchmark starten
     ```
   - **macOS / Linux (z. B. direkt auf dem Mac Studio):**
     ```bash
     chmod +x start.sh
     ./start.sh                           # Streamlit Web-UI
     ./start.sh chat                      # Multi-Turn Hybrid-Vision-Chat
     ./start.sh ingest pfad/datei.pdf     # PDF einlesen
     ```

Alternativ direkt über `uv run`:

```bash
uv sync --python 3.12
uv run vision-rag status
uv run vision-rag ingest pfad/zu/dokument.pdf --workers 6
uv run vision-rag ask "Fasse die wichtigsten Risiken und Kennzahlen zusammen." --mode hybrid_vision --max-pages 5
uv run vision-rag chat --mode hybrid_vision
uv run streamlit run src/vision_rag/app.py
```

---

## Sicherheit & Datenschutz

- **Keine Geheimnisse im Repo:** API-Keys und lokale Endpunkte liegen ausschließlich in `.env` (via `.gitignore` ausgeschlossen).
- **100 % lokal:** Weder PDFs noch Seitenbilder noch Embeddings verlassen das eigene Netzwerk.
- **Keine Laufzeitdaten im Git:** `data/pages/`, `data/qdrant_storage/`, `data/vision_rag.db`, `data/sample_pdfs/` und `data/uploads/` sind standardmäßig in `.gitignore` ausgeschlossen.
