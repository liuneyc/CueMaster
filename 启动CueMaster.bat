@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title CueMaster
if not exist ".venv\Scripts\python.exe" (
    echo CueMaster: missing .venv\Scripts\python.exe. Please restore the local environment.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 launch_windows.py
if errorlevel 1 (
    echo CueMaster could not start. See the error above.
    pause
    exit /b 1
)
