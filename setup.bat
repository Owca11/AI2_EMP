@echo off
REM ============================================================
REM  AMP Screening Tool - one-time setup + ESM-2 smoke test
REM  Just double-click this file. Everything is written to
REM  setup_log.txt in this folder.
REM ============================================================

cd /d "%~dp0"
set LOG=setup_log.txt

echo Setting up the AMP screening project. This takes a few minutes.
echo Everything is also being written to %LOG%
echo.


(
  echo ===== AMP project setup =====
  echo Started: %DATE% %TIME%
  echo.

  echo --- Python version ---
  py -3 --version 2>&1
  echo.

  echo --- Creating virtual environment ---
  py -3 -m venv .venv 2>&1

  echo --- Upgrading pip ---
  .venv\Scripts\python.exe -m pip install --upgrade pip 2>&1

  echo --- Installing dependencies ^(CPU-only torch^) ---
  .venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu 2>&1

  echo.
  echo --- Running ESM-2 smoke test ---
  .venv\Scripts\python.exe 00_smoke_test_esm2.py 2>&1

  echo.
  echo Finished: %DATE% %TIME%
) > "%LOG%" 2>&1

type "%LOG%"

echo.
echo ============================================================
echo  Done. Full output saved to setup_log.txt
echo  Leave this window open or close it - either is fine.
echo ============================================================
pause
