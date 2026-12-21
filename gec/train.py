import argparse
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

from gec.data import MODEL, REVISION, encode_prompt, load_csv, set_cpu_threads, train_dev_split

MAX_TOKENS = 6144


def make_examples(tokenizer, rows):
    examples = []
    for row in rows:
        prompt = encode_prompt(tokenizer, row['source'])
        target = tokenizer.encode(row['target'], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prompt) + len(target) <= MAX_TOKENS:
            examples.append({'input_ids': prompt + target, 'labels': [-100] * len(prompt) + target})
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    rows = load_csv('train.csv')
    if not args.full:
        rows, _ = train_dev_split(rows)
    if args.smoke:
        rows = sorted(rows, key=lambda row: len(row['source']) + len(row['target']))
        rows = rows[:14] + rows[-2:]

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    examples = make_examples(tokenizer, rows)
    print(f'train examples {len(examples)} | skipped (> {MAX_TOKENS} tokens) {len(rows) - len(examples)} | '
          f'tokens/epoch {sum(len(e["input_ids"]) for e in examples):,} | cpu threads {set_cpu_threads()}')

    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map='auto')
    print(f'base model parameters: {model.num_parameters() / 1e9:.3f} B (limit 8 B)')
    assert model.num_parameters() <= 8e9
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    ))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        train_dataset=examples,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        args=TrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            max_steps=3 if args.smoke else -1,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1 if args.smoke else 8,
            train_sampling_strategy='group_by_length',
            optim='adamw_torch',
            learning_rate=2e-4,
            lr_scheduler_type='cosine',
            warmup_steps=0.03,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            logging_steps=5,
            save_strategy='epoch',
            save_only_model=True,
            report_to='none',
            seed=42,
        ),
    )
    started = time.time()
    trainer.train()
    trainer.save_model(f'{args.out}/final')
    tokenizer.save_pretrained(f'{args.out}/final')
    print(f'done in {(time.time() - started) / 60} min -> {args.out}')


if __name__ == '__main__':
    main()
