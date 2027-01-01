@echo off
rem Обучение на Windows: train.cmd [минуты] — по умолчанию 60
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONPATH=%CD%\src

where py >nul 2>nul
if %errorlevel%==0 (set "PY=py") else (set "PY=python")

set "MIN=%~1"
if "%MIN%"=="" set "MIN=60"

%PY% -c "import numpy" 2>nul
if errorlevel 1 %PY% -m pip install --quiet numpy

%PY% scripts\prepare.py
if errorlevel 1 goto :fail

echo Учу языковую модель %MIN% мин. Прервать можно Ctrl+C, продолжить — снова train.cmd.
%PY% -u scripts\train_lm.py --resume --minutes %MIN% --lr 2e-3 --batch 12 --ckpt-every 200 --out weights\lm.npz
echo.
echo Готово. Веса в weights\lm.npz — перезапусти run.cmd, чтобы Нейра их подхватила.
pause
goto :eof

:fail
echo Сборка данных не удалась — смотри текст ошибки выше.
pause
