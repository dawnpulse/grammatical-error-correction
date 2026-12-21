#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=${1:-BohdanKnysh/uk-gec-qwen3-4b-lora}
HF=.venv/bin/hf
[ -x "$HF" ] || HF=hf

echo "=== base model: Qwen/Qwen3-4B-Instruct-2507"
"$HF" download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 > /dev/null

echo "=== LoRA adapter: $REPO -> runs/full/final"
"$HF" download "$REPO" --include "adapter_*" --include "tokenizer*" --include "chat_template.jinja" --local-dir runs/full/final > /dev/null
ls -lh runs/full/final

echo "=== done, start the inference with: ./scripts/inference.sh"
