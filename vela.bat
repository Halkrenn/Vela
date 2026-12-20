@echo off
setlocal
title Vela CLI
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
where python >nul 2>nul
if errorlevel 1 (
    uv run --no-project python -u "%~dp0vela.py" %*
) else (
    python -u "%~dp0vela.py" %*
)
exit /b %errorlevel%
