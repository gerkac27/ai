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

if [ ! -f data/corpus.txt ]; then
  echo "→ корпуса нет, скачиваю…"
  python3 scripts/fetch_corpus.py
fi
if [ ! -f weights/tokenizer.json ]; then
  echo "→ обучаю токенизатор…"
  python3 scripts/train_tokenizer.py
fi
if [ ! -f weights/intent.npz ]; then
  echo "→ обучаю классификатор намерений…"
  python3 scripts/train_intent.py
fi
if [ ! -f weights/lm.npz ]; then
  echo "→ языковой модели нет: обучаю (это долго; можно прервать и запустить снова)…"
  python3 scripts/train_lm.py --minutes 30
fi

exec python3 -m neyra.server --port "$PORT"
