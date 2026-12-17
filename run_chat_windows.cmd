@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

rem V4 Clinical Protocol Lookup - Windows launcher
rem Usage: run_chat_windows.cmd [web^|cli^|check^|help] [extra chat_app.py options]

set "MODE=%~1"
if "%MODE%"=="" set "MODE=web"

set "PYEXE="
set "PYARGS="
if defined PYTHON set "PYEXE=%PYTHON%"
if not defined PYEXE if exist "%~dp0.venv\Scripts\python.exe" set "PYEXE=%~dp0.venv\Scripts\python.exe"
if not defined PYEXE (
  where py >nul 2>nul
  if not errorlevel 1 (
    set "PYEXE=py"
    set "PYARGS=-3"
  )
)
if not defined PYEXE (
  where python >nul 2>nul
  if not errorlevel 1 set "PYEXE=python"
)
if not defined PYEXE (
  echo Python was not found on PATH.
  echo Install Python 3.10 or newer, or set the PYTHON environment variable to python.exe.
  exit /b 9009
)

if /I "%MODE%"=="web" goto :run_web
if /I "%MODE%"=="cli" goto :run_cli
if /I "%MODE%"=="check" goto :run_check
if /I "%MODE%"=="help" goto :usage
if /I "%MODE%"=="--help" goto :usage
if /I "%MODE%"=="-h" goto :usage

echo Unknown mode: %MODE%
goto :usage_error

:run_web
echo Starting browser chat UI. Press Ctrl+C in this window to stop it.
"%PYEXE%" %PYARGS% "%~dp0chat_app.py" %2 %3 %4 %5 %6 %7 %8 %9
exit /b %ERRORLEVEL%

:run_cli
echo Starting terminal chat. Type /help for commands and /exit to quit.
"%PYEXE%" %PYARGS% "%~dp0chat_app.py" --cli %2 %3 %4 %5 %6 %7 %8 %9
exit /b %ERRORLEVEL%

:run_check
"%PYEXE%" %PYARGS% "%~dp0chat_app.py" --check %2 %3 %4 %5 %6 %7 %8 %9
exit /b %ERRORLEVEL%

:usage
echo Usage:
echo   run_chat_windows.cmd                  ^(browser UI, default^)
echo   run_chat_windows.cmd web              ^(browser UI^)
echo   run_chat_windows.cmd cli              ^(terminal chat^)
echo   run_chat_windows.cmd check            ^(dependency/adapter check^)
echo.
echo Extra options follow the mode, for example:
echo   run_chat_windows.cmd cli --mode base --device cpu --precision fp32
echo   run_chat_windows.cmd web --port 8080 --no-open
echo.
echo Environment: set PYTHON=C:\path\to\python.exe to override Python discovery.
exit /b 0

:usage_error
echo Usage: run_chat_windows.cmd [web^|cli^|check^|help] [chat_app.py options]
exit /b 2
