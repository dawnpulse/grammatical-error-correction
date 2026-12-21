# Ukrainian Grammatical Error Correction

LoRA fine-tuning of Qwen3-4B-Instruct-2507 for correcting Ukrainian texts.
Dev edit F1: 58.1 % (starter baseline: 50.57 %). The method and the results are described in `report.pdf`.

Model: [BohdanKnysh/uk-gec-qwen3-4b-lora](https://huggingface.co/BohdanKnysh/uk-gec-qwen3-4b-lora)

## Setup
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python -r requirements.txt
```

## Inference
Needs a GPU with 6 GB (the model is loaded in 4-bit).
```bash
./scripts/load_weights.sh
./scripts/inference.sh
```
Type a text and finish it with an empty line. Ctrl+D quits.

## Training
Runs on a Vast.ai GPU with 48–80 GB (host `vast` in `~/.ssh/config`).
```bash
./scripts/deploy.sh push
./scripts/deploy.sh run
./scripts/deploy.sh pull
```
Put the competition files (`train.csv`, `test.csv`, `sample_submission.csv`) into `data/raw/` first.
The result is `submission.csv`, the adapters are saved to `runs/`.

## Files
```
gec/       data, training, prediction, metric, inference
scripts/   pipeline, Vast.ai deploy, inference, loading the weights
```
