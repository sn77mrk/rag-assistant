#!/usr/bin/env bash
# One command on macOS: venv -> tests -> Ollama + model -> evaluation (SQuAD) -> load test -> results/REPORT.md
#   bash run_all_mac.sh               full run (~30-45 min on an M-series Mac)
#   QUICK=1 bash run_all_mac.sh       small samples (~8 min)
#   LLM_MODEL=qwen3.5:9b bash run_all_mac.sh
set -euo pipefail
cd "$(dirname "$0")"
export LLM_REASONING_EFFORT="${LLM_REASONING_EFFORT:-none}" LLM_MODEL="${LLM_MODEL:-qwen3.5:4b}" TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1

PY=""
for p in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then PY="$p"; break; fi
done
[ -z "$PY" ] && { echo "Python 3.10+ needed: brew install python@3.12"; exit 1; }

echo "==> Python environment ($($PY --version))"
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "==> Tests"
python -m pytest -q tests

echo "==> Ollama ($LLM_MODEL)"
command -v ollama >/dev/null || brew install ollama
if ! curl -s localhost:11434/api/tags >/dev/null; then
  (brew services start ollama >/dev/null 2>&1) || (nohup ollama serve >/tmp/ollama.log 2>&1 &)
  for _ in $(seq 1 30); do curl -s localhost:11434/api/tags >/dev/null && break; sleep 1; done
fi
ollama pull "$LLM_MODEL"

echo "==> Evaluation (downloads SQuAD + models from Hugging Face on the first run)"
ARGS=""
[ "${QUICK:-0}" = "1" ] && ARGS="--quick"
caffeinate -is python -m eval.run_all $ARGS 2>&1 | tee results_run.log

echo
echo "Done: results/REPORT.md"
echo "Try the API:  source .venv/bin/activate && uvicorn app.main:app --port 8000   then open http://localhost:8000/docs"
