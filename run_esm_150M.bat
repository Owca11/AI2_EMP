@echo off
REM ESM-2 150M instead of 35M. First run downloads ~600 MB and embeds
REM ~11k peptides (expect roughly 7 minutes). Cached separately from 35M,
REM so the 35M results stay intact for comparison.
cd /d "%~dp0"
.venv\Scripts\python.exe 07_esm_model.py --model facebook/esm2_t30_150M_UR50D > esm150_log.txt 2>&1
type esm150_log.txt
echo.
echo Saved to esm150_log.txt
pause
