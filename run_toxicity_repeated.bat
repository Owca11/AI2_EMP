@echo off
REM Repeated splits for the toxicity head, same test as the activity head.
cd /d "%~dp0"
.venv\Scripts\python.exe 09_repeated_splits.py --tag tox > toxicity_repeated_log.txt 2>&1
type toxicity_repeated_log.txt
echo.
pause
