@echo off
cd /d "%~dp0"
echo Running the scale benchmark. Takes a few minutes.
.venv\Scripts\python.exe 02_scale_benchmark.py > benchmark_log.txt 2>&1
type benchmark_log.txt
echo.
echo Saved to benchmark_log.txt
pause
