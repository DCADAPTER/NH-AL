import json
from pathlib import Path
import numpy as np

for method in ['AK-MCS-C2', 'AK-MCS-EFF', 'AK-MCS-U', 'ABSVR-Epsilon', 'ABSVR-SSIS-Epsilon', 'ABSVR-LS']:
    fpath = Path(f'runs/{method}/rep_001/nh/selection.jsonl')
    if fpath.is_file():
        with open(fpath, 'r', encoding='utf-8') as f:
            lines = [json.loads(line) for _, line in zip(range(3), f)]
        if lines:
            print(f"=== {method} (nh) ===")
            rec = lines[0]
            print("  Keys:", list(rec.keys()))
            print("  x_reference:", rec.get('x_reference'))
            print("  x_selected / x:", rec.get('x_selected', rec.get('x')))
            print("  nh_diagnostics:", rec.get('nh_diagnostics'))
