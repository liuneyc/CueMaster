@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".cache\" type nul > ".cache\windows-demo.stop"
