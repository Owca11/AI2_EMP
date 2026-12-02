@echo off
REM FULL download. Roughly an hour. Resumable - safe to close and rerun.
cd /d "%~dp0"
echo === Full DBAASP download. This takes about an hour. ===
echo You can close this window and rerun it later; it resumes.
echo.
.venv\Scripts\python.exe 03_download_dbaasp.py > data_log_full.txt 2>&1
.venv\Scripts\python.exe 04_build_dataset.py >> data_log_full.txt 2>&1
type data_log_full.txt
echo.
pause
