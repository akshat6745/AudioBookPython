#!/bin/zsh
# setup.sh: the Python this folder's tools need, in local/venv (git-ignored). Safe to run again.
cd "$(dirname "$0")/../.." || exit 1
[ -x local/venv/bin/python ] || python3.11 -m venv local/venv || exit 1
local/venv/bin/python -c 'import anthropic, structlog, boto3, pydantic_settings' 2>/dev/null ||
  local/venv/bin/pip install -q -r requirements.txt anthropic pytest || exit 1
[ -d downloads/ai_eval/qwen4ar/input/ds ] || { echo "missing downloads/ai_eval/qwen4ar/input/ds (the notes rules the readers load)"; exit 1; }
command -v claude >/dev/null || { echo "the claude command is not installed"; exit 1; }
echo ready
