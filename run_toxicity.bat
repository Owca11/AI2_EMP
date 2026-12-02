@echo off
REM The toxicity head, end to end. No new download: the hemolysis data is
REM already in data\raw. ESM-2 embeddings are reused from the activity run,
REM so this is minutes, not half an hour.
cd /d "%~dp0"
set L=toxicity_log.txt

echo === 1/4 building the toxicity dataset from hemolysis data ===
.venv\Scripts\python.exe 10_build_toxicity.py > "%L%" 2>&1
echo === 2/4 clustering + splits ===
.venv\Scripts\python.exe 05_cluster_split.py --tag tox >> "%L%" 2>&1
echo === 3/4 physicochemical baseline ===
.venv\Scripts\python.exe 06_features_baseline.py --tag tox >> "%L%" 2>&1
echo === 4/4 ESM-2 150M ===
.venv\Scripts\python.exe 07_esm_model.py --tag tox --model facebook/esm2_t30_150M_UR50D >> "%L%" 2>&1

echo.
echo === done, full output in %L% ===
type "%L%"
pause
