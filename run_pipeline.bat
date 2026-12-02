@echo off
REM Full pipeline on the finished dataset: parse, cluster, baseline, ESM-2.
cd /d "%~dp0"
set L=pipeline_log.txt

echo === 1/4 parsing records ===
.venv\Scripts\python.exe 04_build_dataset.py > "%L%" 2>&1
echo === 2/4 clustering + splits ===
.venv\Scripts\python.exe 05_cluster_split.py >> "%L%" 2>&1
echo === 3/4 physicochemical baseline ===
.venv\Scripts\python.exe 06_features_baseline.py >> "%L%" 2>&1
echo === 4/4 ESM-2 (first run embeds ~11k peptides, a few minutes) ===
.venv\Scripts\python.exe 07_esm_model.py >> "%L%" 2>&1

echo.
echo === done, full output in %L% ===
pause
