@echo off
title GoPro Recorder
cd /d "%~dp0"
set PY=venv\Scripts\python.exe
if not exist "%PY%" set PY=..\venv\Scripts\python.exe
"%PY%" gopro_app.py
if errorlevel 1 pause
