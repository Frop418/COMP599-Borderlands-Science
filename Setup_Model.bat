@echo off
setlocal
pushd "%~dp0" || exit /b 1
echo 1/4 Preparing the private Python environment...
set "UV_CACHE_DIR=%CD%\.bls-local\cache"
set "UV_PYTHON_INSTALL_DIR=%CD%\.bls-local\python"
set "UV_NATIVE_TLS=true"
set "UV_HTTP_TIMEOUT=180"
set "UV_DIR=.bls-local\uv-0.9.18-win"
set "UV=%UV_DIR%\uv.exe"
if exist "%UV%" goto environment
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $d=$env:UV_DIR; New-Item -ItemType Directory -Force -Path $d | Out-Null; $z=Join-Path $d 'uv.zip'; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/download/0.9.18/uv-x86_64-pc-windows-msvc.zip' -OutFile $z; if ((Get-FileHash -Algorithm SHA256 -LiteralPath $z).Hash -ne '28cbe5d30907a774bfe27a517a39b494ec6f7d3816bda8bbf6f9645490449182') {throw 'Installer checksum failed'}; Expand-Archive -LiteralPath $z -DestinationPath $d -Force"
if errorlevel 1 goto failed
:environment
if exist ".venv\pyvenv.cfg" goto packages
"%UV%" venv --python 3.12 .venv
if errorlevel 1 goto failed
:packages
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 'Move the existing incompatible .venv aside and retry.')"
if errorlevel 1 goto failed
echo 2/4 Installing notebook and agent dependencies...
"%UV%" pip install --python .venv\Scripts\python.exe -r requirements-notebook.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -u scripts\check_model.py
if errorlevel 1 goto failed
popd
pause
exit /b 0
:failed
echo Setup stopped. Check the error above and rerun this file to resume.
popd
pause
exit /b 1
