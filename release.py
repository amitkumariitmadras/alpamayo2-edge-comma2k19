import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

root = Path(os.environ["RUN"])
data = root / "data"
manifest = json.loads((data / "manifest.json").read_text())
report = json.loads((root / "comparison.json").read_text())
base = report["baseline_mean_min_ade"]
scores = {k: v["sft_mean_min_ade"] for k, v in report["comparisons"].items()}
best = min(scores, key=scores.get)
errors = []
for file in sorted((data / "validation").glob("*.parquet")):
    x = np.array(pq.read_table(file, columns=["xyz"])["xyz"].to_pylist())[:, :, :2]
    pred = (x[:, 19] - x[:, 14])[:, None, :] * np.arange(1, 65)[None, :, None] / 5
    errors.extend(np.linalg.norm(x[:, 20:] - pred, axis=-1).mean(axis=1))
summary = {
    "validation_examples": len(errors),
    "constant_velocity_ADE_m": float(np.mean(errors)),
    "base_minADE6_m": base,
    "tuned_minADE6_m": scores,
    "selected_tuned": best,
    "tuned_minus_base_m": scores[best] - base,
    "overall_winner": best if scores[best] < base else "base",
}
print(json.dumps(summary, indent=2))
(root / "scores.json").write_text(json.dumps(summary, indent=2))
