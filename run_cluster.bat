@echo off
REM Cluster the peptides and build both splits.
REM Safe to run on a partial dataset - good way to check MMseqs2 works.
cd /d "%~dp0"
.venv\Scripts\python.exe 05_cluster_split.py > cluster_log.txt 2>&1
type cluster_log.txt
echo.
echo Saved to cluster_log.txt
pause
