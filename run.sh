#!/usr/bin/env bash
# Запуск Нейры одной командой: ./run.sh  (по умолчанию порт 8000)
set -e
cd "$(dirname "$0")"
export PYTHONPATH=src
PORT="${PORT:-8000}"

python3 - <<'PY'
import importlib.util, sys
if importlib.util.find_spec("numpy") is None:
    sys.exit("numpy не установлен: pip install numpy")
PY

python3 scripts/prepare.py

exec python3 -m neyra.server --port "$PORT"
