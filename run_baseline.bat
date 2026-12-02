@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe 06_features_baseline.py > baseline_log.txt 2>&1
type baseline_log.txt
echo.
pause
