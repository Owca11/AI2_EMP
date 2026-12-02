@echo off
REM Bootstrap confidence intervals. A few minutes (refits models many times).
cd /d "%~dp0"
.venv\Scripts\python.exe 08_significance.py > significance_log.txt 2>&1
type significance_log.txt
echo.
pause
