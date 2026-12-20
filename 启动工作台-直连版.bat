@echo off
chcp 65001 >nul
title Local AI Launcher
cd /d "%~dp0"

set "PYW=PYTHON_EXE\pythonw.exe"
set "WEB=web_server.py"

rem --- preflight: fail loud via GUI message box (no lingering terminal) ---
if not exist "%PYW%" goto :err_python
if not exist "%WEB%" goto :err_web
if not exist "%~dp0_runtime\llama\llama-server.exe" goto :err_llama

rem --- idempotent: if web already listening, do nothing ---
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 goto :eof

rem --- launch with pythonw: NO console window at all.
rem     web_server: warm embedding -> spawn hidden llama -> lifecycle watchdog
rem     -> open Chrome --app window. Closing that window shuts everything down.
rem     Diagnostics: runtime.log in this folder. ---
start "" /D "%~dp0" "%PYW%" "%WEB%"
exit /b 0

:err_python
call :msg "Python not found: %PYW%"
exit /b 1
:err_web
call :msg "web_server.py not found in app folder"
exit /b 1
:err_llama
call :msg "llama-server.exe not found in _runtime\llama"
exit /b 1

:msg
powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.MessageBox]::Show('%~1','Launcher Error','OK','Error')" >nul 2>&1
exit /b 0
