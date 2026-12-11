<#
.SYNOPSIS
    Ein-Klick-Starter fuer Vision-First Local RAG (Web-UI, Chat, Ingest, Status, Benchmark).
.EXAMPLE
    .\start.ps1                          # Startet die interaktive Streamlit Web-UI
    .\start.ps1 status                   # Prueft OMLX-Verbindung & Qdrant-Audit
    .\start.ps1 chat                     # Startet den Multi-Turn Hybrid-Vision-Chat
    .\start.ps1 ingest "C:\Pfad\a.pdf"   # Liest ein PDF oder einen Ordner ein
    .\start.ps1 benchmark                # Startet den 3-Modi-Benchmark
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("ui", "chat", "status", "ingest", "benchmark")]
    [string]$Mode = "ui",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"

if (-not (Test-Path ".env")) {
    Write-Host "[HINWEIS] Keine .env gefunden - kopiere .env.example nach .env ..." -ForegroundColor Yellow
    Copy-Item ".env.example" ".env"
    Write-Host "Bitte OMLX_BASE_URL und OMLX_API_KEY in .env eintragen und erneut starten." -ForegroundColor Yellow
    exit 1
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[FEHLER] 'uv' ist nicht installiert: https://docs.astral.sh/uv/" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path ".venv")) {
    Write-Host "[SETUP] Installiere Abhaengigkeiten mit uv sync ..." -ForegroundColor Cyan
    uv sync --python 3.12
}

switch ($Mode) {
    "ui" {
        Write-Host "Starte Vision-First RAG Web-UI auf http://localhost:8501 ..." -ForegroundColor Cyan
        uv run streamlit run src/vision_rag/app.py @ExtraArgs
    }
    "chat" {
        uv run vision-rag chat --mode hybrid_vision @ExtraArgs
    }
    "status" {
        uv run vision-rag status @ExtraArgs
    }
    "ingest" {
        if (-not $ExtraArgs -or $ExtraArgs.Count -eq 0) {
            Write-Host "Bitte PDF-Pfad angeben: .\start.ps1 ingest 'pfad\zu\datei.pdf'" -ForegroundColor Yellow
            exit 1
        }
        uv run vision-rag ingest @ExtraArgs
    }
    "benchmark" {
        uv run vision-rag benchmark --max-pages 4 @ExtraArgs
    }
}
