import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from gec.data import MODEL, REVISION, encode_prompt
from gec.metric import TOKEN, extract_edits, normalize

ADAPTER = Path(__file__).resolve().parent.parent / 'runs' / 'full' / 'final'


def load(adapter):
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, device_map='auto',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                               bnb_4bit_compute_dtype=torch.float16),
    )
    model = PeftModel.from_pretrained(model, adapter)
    return model.eval(), tokenizer


def correct(model, tokenizer, text):
    prompt = torch.tensor([encode_prompt(tokenizer, text)], device=model.device)
    max_new_tokens = int(1.5 * len(tokenizer.encode(text, add_special_tokens=False))) + 64
    with torch.inference_mode():
        output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                                max_new_tokens=max_new_tokens)
    tokens = output[0, prompt.shape[1]:].tolist()
    if not set(tokens) & set(model.generation_config.eos_token_id):
        return text
    return tokenizer.decode(tokens, skip_special_tokens=True).strip() or text


def show_edits(source, correction):
    source_tokens = TOKEN.findall(normalize(source))
    edits = sorted(extract_edits(source_tokens, TOKEN.findall(normalize(correction))))
    print(f'\nEdits: {len(edits)}')
    for start, end, replacement in edits:
        print(f"  {' '.join(source_tokens[start:end]) or 'null'} → {' '.join(replacement) or 'null'}")


def read_text():
    print('\nText (an empty line to finish, Ctrl+D to quit):')
    lines = []
    while (line := input()) != '':
        lines.append(line)
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', default=str(ADAPTER))
    args = parser.parse_args()

    model, tokenizer = load(args.adapter)
    while True:
        try:
            text = read_text()
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip():
            correction = correct(model, tokenizer, text)
            print(f'\nCorrection:\n{correction}')
            show_edits(text, correction)


if __name__ == '__main__':
    main()
