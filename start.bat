@echo off
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

if not exist ".env" (
    echo [HINWEIS] Keine .env gefunden - kopiere .env.example nach .env ...
    copy ".env.example" ".env" >nul
    echo Bitte trage deine OMLX_BASE_URL und OMLX_API_KEY in .env ein und starte erneut.
    pause
    exit /b 1
)

where uv >nul 2>&1
if errorlevel 1 (
    echo [FEHLER] 'uv' wurde nicht gefunden. Bitte installieren: https://docs.astral.sh/uv/
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [SETUP] Erstelle Python-Umgebung mit uv sync ...
    uv sync --python 3.12
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

echo.
echo ====================================================================
echo   Vision-First Local RAG - Web-UI startet auf http://localhost:8501
echo   (Beenden mit Strg+C)
echo ====================================================================
echo.
uv run streamlit run src/vision_rag/app.py
if errorlevel 1 pause
