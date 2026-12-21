import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from gec.data import MODEL, REVISION, encode_prompt, load_csv, set_cpu_threads, train_dev_split
from gec.metric import edit_counts, edit_metrics


def correct(model, tokenizer, sources, batch_size=16):
    tokenizer.padding_side = 'left'
    stop_ids = set(model.generation_config.eos_token_id)
    corrections, outcomes = [None] * len(sources), Counter()
    order = sorted(range(len(sources)), key=lambda i: -len(sources[i]))
    started, generated = time.time(), 0
    for start in range(0, len(order), batch_size):
        batch_ids = order[start:start + batch_size]
        prompts = [encode_prompt(tokenizer, sources[i]) for i in batch_ids]
        batch = tokenizer.pad({'input_ids': prompts}, return_tensors='pt').to(model.device)
        longest = max(len(tokenizer.encode(sources[i], add_special_tokens=False)) for i in batch_ids)
        with torch.inference_mode():
            output = model.generate(**batch, do_sample=False, max_new_tokens=int(1.5 * longest) + 64)
        for i, tokens in zip(batch_ids, output[:, batch['input_ids'].shape[1]:].tolist()):
            end = next((k for k, t in enumerate(tokens) if t in stop_ids), None)
            text = tokenizer.decode(tokens[:end], skip_special_tokens=True).strip()
            generated += len(tokens) if end is None else end
            if end is None:
                corrections[i], outcome = sources[i], 'copy_on_generation_limit'
            elif not text:
                corrections[i], outcome = sources[i], 'copy_on_empty_output'
            else:
                corrections[i], outcome = text, 'generated'
            outcomes[outcome] += 1
        elapsed = time.time() - started
        print(f'  {start + len(batch_ids)}/{len(sources)} docs | {generated / elapsed:.0f} tok/s | '
              f'{elapsed / 60:.1f} min', flush=True)
    return corrections, outcomes


def write_submission(rows, corrections):
    sample_ids = [row['id'] for row in load_csv('sample_submission.csv')]
    assert sorted(sample_ids) == sorted(row['id'] for row in rows)
    assert all(text.strip() for text in corrections)
    with open('submission.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'correction'])
        writer.writerows((row['id'], text) for row, text in zip(rows, corrections))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    set_cpu_threads()
    rows = train_dev_split(load_csv('train.csv'))[1] if args.split == 'dev' else load_csv('test.csv')
    if args.smoke:
        rows = sorted(rows, key=lambda row: len(row['source']))[:4]
    print(f'{args.split}: {len(rows)} documents', flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map='auto')
    print(f'base model parameters: {model.num_parameters() / 1e9:.3f} B (limit 8 B)')
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    corrections, outcomes = correct(model, tokenizer, [row['source'] for row in rows])

    if args.split == 'test':
        write_submission(rows, corrections)
        changed = sum(text != row['source'] for row, text in zip(rows, corrections))
        print(f'wrote submission.csv: {len(rows)} rows | changed {changed} | outcomes {dict(outcomes)}')
        return

    adapter = Path(args.adapter)
    with open(adapter / 'dev_predictions.jsonl', 'w', encoding='utf-8') as f:
        for row, text in zip(rows, corrections):
            f.write(json.dumps({**row, 'prediction': text}, ensure_ascii=False) + '\n')
    metrics = edit_metrics(edit_counts(row['source'], row['target'], text) for row, text in zip(rows, corrections))
    state = adapter / 'trainer_state.json'
    metrics['epoch'] = json.loads(state.read_text())['epoch'] if state.exists() else None
    (adapter / 'dev_metrics.json').write_text(json.dumps(metrics, indent=2))
    print(f"{adapter}: {len(rows)} docs | epoch {metrics['epoch']} | F1 {metrics['f1']:.4f} "
          f"(P {metrics['precision']:.3f} R {metrics['recall']:.3f}) | outcomes {dict(outcomes)}")


if __name__ == '__main__':
    main()
