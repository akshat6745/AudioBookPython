#!/bin/zsh
# Start the self-hosted model for "Ask the book" on this Mac (Ollama + Qwen3-4B Instruct: answers directly, no hidden reasoning;
# ~2.5 GB download once, ~3.5 GB RAM while running).
#   scripts/local/start_chat_model.sh [model]
# Stop it with Ctrl-C. The backend finds it at http://127.0.0.1:11434/v1.
set -e
model=${1:-qwen3:4b-instruct}
free=$(memory_pressure | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2}')
echo "Memory free: ${free}%"
if [ "${free:-0}" -lt 20 ]; then
  echo "Less than 20% memory free: close something first (this Mac has 16 GB)."; exit 1
fi
command -v ollama >/dev/null || brew install ollama
# Keep one model loaded at a time; unload after 10 idle minutes.
export OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=10m OLLAMA_HOST=127.0.0.1:11434
ollama serve &
server=$!
trap "kill $server 2>/dev/null" EXIT
until curl -s http://127.0.0.1:11434/api/version >/dev/null; do sleep 1; done
ollama pull $model
echo "Ready: $model at http://127.0.0.1:11434/v1 (Ctrl-C to stop)"
wait $server
