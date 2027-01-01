@echo off
rem Запуск Нейры на Windows одной командой: run.cmd
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONPATH=%CD%\src

where py >nul 2>nul
if %errorlevel%==0 (set "PY=py") else (set "PY=python")

%PY% -c "import numpy" 2>nul
if errorlevel 1 (
  echo → ставлю numpy...
  %PY% -m pip install --quiet numpy
)

%PY% scripts\prepare.py
if errorlevel 1 goto :fail

start "" http://localhost:8000
echo Нейра запускается: http://localhost:8000   (закрыть — Ctrl+C)
%PY% -u -m neyra.server --port 8000
goto :eof

:fail
echo.
echo Что-то не собралось. Скопируй текст ошибки выше — по нему видно, чего не хватает.
pause
