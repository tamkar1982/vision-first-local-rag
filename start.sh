#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8

if [ ! -f ".env" ]; then
  echo "[HINWEIS] Keine .env gefunden - kopiere .env.example nach .env ..."
  cp .env.example .env
  echo "Bitte OMLX_BASE_URL und OMLX_API_KEY in .env eintragen und erneut starten."
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[FEHLER] 'uv' ist nicht installiert: https://docs.astral.sh/uv/"
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[SETUP] Installiere Abhaengigkeiten mit uv sync ..."
  uv sync --python 3.12
fi

MODE="${1:-ui}"
shift || true

case "$MODE" in
  ui)
    echo "Starte Vision-First RAG Web-UI auf http://localhost:8501 ..."
    exec uv run streamlit run src/vision_rag/app.py "$@"
    ;;
  chat)
    exec uv run vision-rag chat --mode hybrid_vision "$@"
    ;;
  status)
    exec uv run vision-rag status "$@"
    ;;
  ingest)
    exec uv run vision-rag ingest "$@"
    ;;
  benchmark)
    exec uv run vision-rag benchmark --max-pages 4 "$@"
    ;;
  *)
    echo "Nutzung: ./start.sh [ui|chat|status|ingest <pfad.pdf>|benchmark]"
    exit 1
    ;;
esac
