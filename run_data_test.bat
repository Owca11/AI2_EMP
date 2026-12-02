@echo off
REM Quick validation run: only 200 records. Takes ~2 minutes.
cd /d "%~dp0"
echo === Test run: 200 peptides only ===
.venv\Scripts\python.exe 03_download_dbaasp.py --max 200 > data_log.txt 2>&1
.venv\Scripts\python.exe 04_build_dataset.py >> data_log.txt 2>&1
type data_log.txt
echo.
echo Saved to data_log.txt
pause
