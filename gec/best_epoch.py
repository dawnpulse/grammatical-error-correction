import json
import sys
from pathlib import Path

results = []
for path in Path(sys.argv[1]).glob('checkpoint-*/dev_metrics.json'):
    results.append({**json.loads(path.read_text()), 'checkpoint': str(path.parent)})
for m in sorted(results, key=lambda m: m['epoch']):
    print(f"epoch {m['epoch']:.0f}: F1 {m['f1']:.4f} (P {m['precision']:.3f} R {m['recall']:.3f})", file=sys.stderr)
best = max(results, key=lambda m: m['f1'])
print(f"best: {best['checkpoint']} (epoch {best['epoch']:.0f}), dev F1 {best['f1']:.4f}", file=sys.stderr)
print(round(best['epoch']))
