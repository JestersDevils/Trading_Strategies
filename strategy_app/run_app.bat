@echo off
rem One launcher for everything in this repo:
rem   Strategy Lab     http://localhost:8501         (stocks; Sports lead-lag measurement)  - this window
rem   NFL Lines Lab    http://127.0.0.1:5001/trading (NFL odds + Kalshi trading)          - its own minimised window
rem Both use the same Python. Missing packages are installed on the first run.
rem Run from the repo root so .streamlit\config.toml (localhost only) is picked up.
setlocal
cd /d "%~dp0.."

python -c "import streamlit, alpaca, duckdb, flask, dotenv, apscheduler, cryptography" >nul 2>nul
if errorlevel 1 (
    echo Installing the packages both apps need. This takes a few minutes the first time...
    python -m pip install -q --disable-pip-version-check -r strategy_app\requirements.txt -r nfl_lines_lab\requirements.txt
    if errorlevel 1 (
        echo Package install failed. Is Python on PATH?
        pause
        exit /b 1
    )
)

if not exist "nfl_lines_lab\.env" (
    copy "nfl_lines_lab\.env.example" "nfl_lines_lab\.env" >nul
    echo Created nfl_lines_lab\.env - add your Odds API key there or in either app.
)

rem NFL Lines Lab in its own minimised window (no browser tab: use the link in Strategy Lab's sidebar).
rem If it is already running it just says so and the window closes.
start "NFL Lines Lab" /min python nfl_lines_lab\app_main.py --no-browser

python -m streamlit run strategy_app\app.py
endlocal
