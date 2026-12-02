@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe 01_embedding_check.py > check_log.txt 2>&1
type check_log.txt
echo.
echo Saved to check_log.txt
pause
