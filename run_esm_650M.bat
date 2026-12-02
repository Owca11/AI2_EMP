@echo off
REM ESM-2 650M. Downloads ~2.5 GB, then embeds ~11k peptides.
REM Expect roughly 30-40 minutes in total. Go build furniture.
REM
REM If it dies with a memory error, rerun with a smaller batch:
REM   .venv\Scripts\python.exe 07_esm_model.py --model facebook/esm2_t33_650M_UR50D --batch 4
cd /d "%~dp0"
echo Starting ESM-2 650M. This takes about half an hour.
echo Output goes to esm650_log.txt as it runs.
echo.
.venv\Scripts\python.exe 07_esm_model.py --model facebook/esm2_t33_650M_UR50D > esm650_log.txt 2>&1
echo.
echo === finished ===
type esm650_log.txt
echo.
pause
