#!/usr/bin/env bash
set -euo pipefail
HOST=${HOST:-vast}
DIR=/workspace/train-llm
LOCAL=$(cd "$(dirname "$0")/.." && pwd)
ENV='export PATH=/venv/main/bin:$PATH HF_HOME=/workspace/.hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0'

remote() {
    for attempt in 1 2 3 4 5; do
        ssh -o ConnectTimeout=10 "$HOST" "$ENV; mkdir -p $DIR && cd $DIR && $1" && return 0 || code=$?
        [ "$code" -ne 255 ] && return "$code"
        sleep 10
    done
    return 255
}

case "${1:-}" in
    push)
        rsync -az "$LOCAL/gec" "$LOCAL/scripts" "$LOCAL/requirements.txt" "$HOST:$DIR/"
        rsync -az "$LOCAL"/data/raw/*.csv "$HOST:$DIR/data/raw/"
        remote "pip install -q -r requirements.txt && hf download Qwen/Qwen3-4B-Instruct-2507 \
                --revision cdbee75f17c01a7cc42f958dc650907174af0554 > /dev/null && nvidia-smi"
        ;;
    smoke)
        remote "mkdir -p logs && tmux new -d -s smoke '$ENV; set -o pipefail; { python -m gec.train --out runs/smoke --smoke && \
                python -m gec.predict --adapter runs/smoke/final --split dev --smoke; } 2>&1 | tee logs/smoke.log; \
                echo EXIT=\$? >> logs/smoke.log'"
        ;;
    run)
        remote "mkdir -p logs && tmux new -d -s run '$ENV; set -o pipefail; bash scripts/pipeline.sh 2>&1 | tee logs/pipeline.log; \
                echo EXIT=\$? >> logs/pipeline.log'"
        ;;
    logs)
        remote "tail -n 30 -f logs/${2:-pipeline}.log"
        ;;
    status)
        remote "tmux ls || true; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv"
        ;;
    pull)
        rsync -az --update --exclude smoke "$HOST:$DIR/runs" "$HOST:$DIR/logs" "$HOST:$DIR/submission.csv" "$LOCAL/"
        ;;
    *)
        echo "usage: $0 push | smoke | run | logs [smoke|pipeline] | status | pull"
        ;;
esac
