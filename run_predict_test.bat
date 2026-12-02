@echo off
REM Smoke-tests the app's prediction interface: prints the model card and
REM scores four peptides, one of which must be rejected.
cd /d "%~dp0"
.venv\Scripts\python.exe amp_predict.py
echo.
pause
