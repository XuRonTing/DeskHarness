@echo off
chcp 65001 >nul
title Local AI Launcher
cd /d "%~dp0"

set "PYW=pythonw.exe"
set "WEB=web_server.py"

if not exist "%~dp0_runtime\llama\llama-server.exe" goto :err_llama

netstat -ano | findstr ":8765" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 goto :eof

start "" /D "%~dp0" "%PYW%" "%WEB%"
exit /b 0

:err_llama
call :msg "llama-server.exe not found in _runtime\llama"
exit /b 1

:msg
powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.MessageBox]::Show('%~1','Launcher Error','OK','Error')" >nul 2>&1
exit /b 0
