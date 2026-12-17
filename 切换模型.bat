@echo off
chcp 65001 >nul
title Switch Local Model
cd /d "%~dp0"

rem Usage: switch_model.bat gemma4  |  switch_model.bat inkling2mini
rem Sets LOCAL_AGENT_MODEL env var; runtime_manager.MODEL_SLOTS picks the slot.

set "SLOT=%~1"
if "%SLOT%"=="" goto :usage
if /I "%SLOT%"=="gemma4" goto :valid
if /I "%SLOT%"=="inkling2mini" goto :valid
goto :usage

:valid
set "PYW=pythonw.exe"
set "PY=python.exe"

rem 1) graceful shutdown (ignore if service not running)
"%PY%" -c "import urllib.request; urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8765/api/shutdown',data=b'{}',headers={'Content-Type':'application/json'},method='POST'),timeout=3)" >nul 2>&1

rem 2) wait for port release (max ~15s)
:waitloop
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul 2>&1
if errorlevel 1 goto :launched
set /a TRIES=%TRIES%+1
if %TRIES% GEQ 30 goto :launched
ping -n 1 127.0.0.1 >nul
goto :waitloop

:launched
set "LOCAL_AGENT_MODEL=%SLOT%"
start "" /D "%~dp0" "%PYW%" "web_server.py"
echo Switched model slot: %SLOT% (see runtime.log)
exit /b 0

:usage
echo Usage: switch_model.bat gemma4 ^| inkling2mini
exit /b 1
