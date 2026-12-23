@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u scripts\check_model.py
) else (
    py -3.12 -u scripts\check_model.py
)
set "result=%errorlevel%"
if not "%result%"=="0" echo Setup incomplete. Check the message above and install Python 3.12 with the Python launcher. See README.md.
popd
pause
exit /b %result%
