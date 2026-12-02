@echo off
REM Re-parse the already-downloaded records. No re-download. Seconds.
cd /d "%~dp0"
.venv\Scripts\python.exe 04_build_dataset.py > parse_log.txt 2>&1
type parse_log.txt
echo.
echo Saved to parse_log.txt
pause
