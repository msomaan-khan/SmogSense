@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto ready
py -3.12 -m venv .venv
if not errorlevel 1 goto ready
python -m venv .venv
if errorlevel 1 goto failed
:ready
set "DEPS=requirements.txt"
set "MODULES=streamlit,pandas,numpy,plotly"
if exist "weights\Alert42.pt" set "DEPS=requirements-inference.txt"
if exist "weights\Alert42.pt" set "MODULES=torch,streamlit,pandas,numpy,plotly"
".venv\Scripts\python.exe" -c "import %MODULES%" >nul 2>&1
if not errorlevel 1 goto run
echo Installing packages for the first launch. Keep this window open.
".venv\Scripts\python.exe" -m pip install -r "%DEPS%"
if errorlevel 1 goto failed
:run
echo Keep this window open. Use the URL printed by Streamlit below.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup failed. Check the messages above. Use 64-bit Python 3.12 with internet for setup.
pause
exit /b 1
