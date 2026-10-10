"""Print the gate tables (markdown) from one or more ``results.json``.

    uv run python experiments/fewshot_gate/summarize.py experiments/fewshot_gate/results/*/results.json
"""

import json
import sys
from pathlib import Path

import numpy as np

from run_gate import print_table

for path in sys.argv[1:]:
    res = json.loads(Path(path).read_text())
    print(f"\n## {Path(path).parent.name} (patient key: {res['patient_key']})")
    for k, per_class in res["shots"].items():
        print_table(k, per_class)
        e = {}
        for r in per_class.values():
            for kk, v in r["errors"].items():
                e[kk] = e.get(kk, 0) + v
        tot = sum(e.values())
        print(
            "\nAll error tokens (prototype): "
            + ", ".join(f"{kk} {v / tot:.2f}" for kk, v in e.items())
        )
        print(f"neg FPR (mean over classes): "
              f"{np.nanmean([r['prototype'].get('neg_fpr', np.nan) for r in per_class.values()]):.3f}"
              f"; chosen sigma: {[r['calibration']['sigma'] for r in per_class.values()]}"
              f"; morph: {[tuple(r['calibration']['morph']) for r in per_class.values()]}")
    print(f"skipped: {res['skipped']}")
