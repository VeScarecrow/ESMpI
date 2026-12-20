@echo off
REM Start pI-ESM server on Windows. Uses .\.venv if present, else system python.
cd /d %~dp0
if not defined ESMPI_BACKEND set ESMPI_BACKEND=fp32
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
) else (
    python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
)
