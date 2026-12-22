import csv
import io
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = Path(os.environ["RUN"])
o = r / "report"
o.mkdir(exist_ok=True)


def load(p):
    return json.loads(p.read_text())


s = load(r / "scores.json")
base = s["base_minADE6_m"]
best = s["selected_tuned"]
names = ["base"] + sorted(s["tuned_minADE6_m"], key=lambda n: int(n.split("-")[1]))
n = s["validation_examples"]
train = sum(
    v[0]
    for k, v in load(r / "data/manifest.json")["files"].items()
    if k.startswith("train/")
)
run = load(r / "train/expert_run.json")
vals = [base] + [s["tuned_minADE6_m"][k] for k in names[1:]]
assert n > 0 and np.isfinite(vals).all()
h = load(r / "train/trainer_state.json")["log_history"]
loss = [(x["step"], float(x["loss"])) for x in h if "loss" in x]
v = [(x["step"], float(x["eval_loss"])) for x in h if "eval_loss" in x]
assert v and loss
with (o / "loss.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["step", "loss", "validation_loss"])
    for step, y in loss:
        w.writerow([step, y, dict(v).get(step, "")])
ink = "#132D46"
teal = "#007F72"
orange = "#BD5122"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#B4C5D1",
        "font.size": 11,
    }
)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
ax, b, c = axes
x, y = map(np.array, zip(*loss))
ax.plot(x, y, color="#B7CCD8", lw=1)
window = min(12, len(y))
ax.plot(
    x[window - 1 :],
    np.convolve(y, np.ones(window) / window, mode="valid"),
    color=ink,
    label=f"{window}-step mean",
)
ax.legend(frameon=False)
ax.set(
    title="Expert training loss", xlabel="Optimizer step", ylabel="Flow-matching loss"
)
b.plot(*zip(*v), "o-", color=teal)
b.set(title="Validation loss", xticks=[i for i, _ in v], xlabel="Checkpoint step")
b.margins(y=0.3)
for i, a in v:
    b.annotate(
        f"{a:.4f}", (i, a), xytext=(0, 9), textcoords="offset points", ha="center"
    )
c.barh(
    range(len(names)),
    vals,
    color=[ink if k == "base" else teal if k == best else "#92B7BB" for k in names],
)
c.set(
    yticks=range(len(names)),
    yticklabels=["Base"] + [k.replace("checkpoint-", "Step ") for k in names[1:]],
    xlabel="minADE@6 (m)  ·  lower is better",
    title="Trajectory error at 6.4 seconds",
    xlim=(0, max(vals) * 1.28),
)
c.invert_yaxis()
for i, a in enumerate(vals):
    c.text(a + max(vals) * 0.02, i, f"{a:.3f}", va="center")
fig.savefig(o / "metrics.png", dpi=165)
plt.close(fig)


def read(name, seed):
    d = Path((r / "final-eval" / name / str(seed) / "done").read_text().strip())
    rows = [
        json.loads(line)
        for line in (d / "trajectory_samples.jsonl").read_text().splitlines()
    ]
    xy = [json.loads(line) for line in (d / "xy.jsonl").read_text().splitlines()]
    assert len(rows) == len(xy) == n
    result = {}
    for a, (pred, gt) in zip(rows, xy, strict=True):
        p, t = np.array(pred), np.array(gt)
        assert p.shape == (6, 64, 2) and t.shape == (64, 2)
        score = np.linalg.norm(p - t, axis=-1).mean(axis=1).min()
        assert np.isclose(score, a["min_ade"], atol=2e-5, rtol=2e-4)
        result[(a["clip_id"], a["t0_us"])] = (p, t, a["min_ade"])
    assert len(result) == n
    return result


samples = {}
with (o / "per_seed.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["model", "seed", "examples", "minADE6_m"])
    for k, value in zip(names, vals):
        means = []
        for seed in [42, 43]:
            data = read(k, seed)
            means.append(np.mean([a[2] for a in data.values()]))
            w.writerow([k, seed, len(data), means[-1]])
            if seed == 42 and k in ["base", best]:
                samples[k] = data
        assert np.isclose(np.mean(means), value)
keys = sorted(samples["base"])
fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
for (a, b), key in zip(axes, [keys[0], keys[len(keys) // 2], keys[-1]]):
    clip, t = key
    path = r / "data/validation" / (clip + ".parquet")
    with pq.ParquetFile(path) as f:
        idx = f.read(columns=["timestamps_us"]).to_pylist()
        j = next(i for i, row in enumerate(idx) if row["timestamps_us"][-1] == t)
        row = f.read_row_group(j).to_pylist()[0]
    a.imshow(Image.open(io.BytesIO(row["frames_jpeg"][-1])))
    a.axis("off")
    a.set_title(f"{clip}   ·   {t / 1e6:.2f} s", loc="left")
    for k, color in [("base", orange), (best, teal)]:
        p, target, _ = samples[k][key]
        assert np.allclose(target, np.asarray(row["xyz"])[20:, :2], atol=1e-4)
        for i, q in enumerate(p):
            b.plot(
                q[:, 0],
                q[:, 1],
                color=color,
                alpha=0.7,
                lw=1.2,
                label=k if i == 0 else None,
            )
    b.plot(*target.T, color=ink, lw=2.5, label="Recorded")
    b.set(xlabel="Forward (m)", ylabel="Left (m)")
    b.grid(alpha=0.16)
    b.legend(fontsize=9, frameon=False)
fig.suptitle(
    "Validation scenes   /   six predictions per model, seed 42", weight="bold"
)
fig.savefig(o / "scenes.png", dpi=150)
plt.close(fig)
stats = load(r / "train/train_results.json")
delta = s["tuned_minus_base_m"]
change = f"{100 * delta / base:+.2f}%" if base else "undefined"
summary = (
    f"""# Alpamayo 2 Edge on comma2k19

The lowest tuned validation error came from **{best}**. Its change from the base was **{delta:+.4f} m ({change})**. Negative values indicate improvement.

| Model | minADE@6 in metres |
|---|---:|
"""
    + "".join(f"| {k} | {a:.4f} |\n" for k, a in zip(names, vals))
    + f"""
The single constant-velocity prediction averaged {s["constant_velocity_ADE_m"]:.4f} m ADE. It has no best-of-six advantage.

![Training and benchmark](metrics.png)

The frozen vision-language model conditioned the action expert. Training used {train} windows, {run["steps"]} updates and an effective batch of {run["effective_batch"]}. Runtime was {stats["train_runtime"]:.1f} seconds. Peak allocated memory was {stats["train_peak_cuda_memory_allocated_gib"]:.2f} GiB.

The comparison uses {n} validation windows from {len({k[0].split("-")[0] for k in keys})} drive IDs, seeds 42 and 43 and six candidates. Scores average XY error across 64 steps at 10 Hz before choosing the lowest error for each window. Selecting a trajectory with ground truth is optimistic. The same validation data determined the checkpoint and the reported score. Windows overlap and routes may recur. These descriptive results do not establish safety or independent test performance.

![Camera views and trajectories](scenes.png)

Scenes use the first, middle and last validation events sorted by clip and time. The paths use camera-relative coordinates with independently scaled axes. The recorded path comes from estimated camera poses.
"""
)
(o / "summary.md").write_text(summary)
