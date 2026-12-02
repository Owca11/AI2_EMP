@echo off
REM Repeated clustered vs random splits. Trains many models - allow 15-25 min.
cd /d "%~dp0"
.venv\Scripts\python.exe 09_repeated_splits.py > repeated_log.txt 2>&1
type repeated_log.txt
echo.
pause
