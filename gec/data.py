import csv
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / 'data' / 'raw'

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'

SYSTEM = (
    'Ти коректор українських текстів. Виправ лише граматичні, орфографічні та '
    'пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. '
    'Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст.'
)


def load_csv(name):
    with open(DATA / name, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def train_dev_split(rows, dev_size=0.1, seed=42):
    ids = sorted(row['id'] for row in rows)
    random.Random(seed).shuffle(ids)
    dev_ids = set(ids[:round(len(ids) * dev_size)])
    train = [row for row in rows if row['id'] not in dev_ids]
    dev = [row for row in rows if row['id'] in dev_ids]
    return train, dev


def encode_prompt(tokenizer, source):
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': source}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)


def set_cpu_threads():
    import torch
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.exists() and not quota.read_text().startswith('max'):
        limit, period = quota.read_text().split()
        torch.set_num_threads(min(16, max(1, int(limit) // int(period))))
    return torch.get_num_threads()
