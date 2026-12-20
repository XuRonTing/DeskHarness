@echo off
chcp 65001 >nul
title Switch Local Model
cd /d "%~dp0"

rem ---- Mid-Turn Steering 之后的模型槽位切换（2026-12-16）----
rem 用法： 切换模型.bat gemma4      → 切回 Gemma 4 26B（默认、生产）
rem        切换模型.bat inkling2mini → 切到 Inkling 2 Mini 试跑
rem 原理：设 LOCAL_AGENT_MODEL 环境变量，runtime_manager.MODEL_SLOTS 按名取完整参数。

set "SLOT=%~1"
if "%SLOT%"=="" goto :usage
if /I "%SLOT%"=="gemma4" goto :valid
if /I "%SLOT%"=="inkling2mini" goto :valid
goto :usage

:valid
set "PYW=PYTHON_EXE\pythonw.exe"
set "PY=PYTHON_EXE\python.exe"
if not exist "%PYW%" goto :err_python

rem 1) 优雅关闭当前实例（调 /api/shutdown；服务不在也无所谓）
"%PY%" -c "import urllib.request; urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8765/api/shutdown',data=b'{}',headers={'Content-Type':'application/json'},method='POST'),timeout=3)" >nul 2>&1

rem 2) 等端口释放（最多 ~15s）
:waitloop
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul 2>&1
if errorlevel 1 goto :launched
set /a TRIES=%TRIES%+1
if %TRIES% GEQ 30 goto :launched
ping -n 1 127.0.0.1 >nul
goto :waitloop

:launched
rem 3) 按槽位设环境变量并后台拉起（pythonw 无控制台窗口）
set "LOCAL_AGENT_MODEL=%SLOT%"
start "" /D "%~dp0" "%PYW%" "web_server.py"
echo 已切换模型槽位：%SLOT%（详情见 runtime.log）
exit /b 0

:usage
echo 用法：切换模型.bat gemma4 ^| inkling2mini
exit /b 1

:err_python
echo Python 未找到：%PYW%
exit /b 1
