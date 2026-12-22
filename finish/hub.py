"""Stage a private pair of repos, pin their commits and verify fresh downloads."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

r = Path(os.environ["RUN"])
tools = Path(__file__).resolve().parent
project = tools.parent


def load(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, x):
    t = p.with_suffix(".next")
    t.write_text(json.dumps(x, indent=2))
    t.replace(p)


def place(src, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


scores = load(r / "scores.json")
manifest = load(r / "data/manifest.json")
best = scores["selected_tuned"]
if not best.startswith("checkpoint-") or not best[11:].isdigit():
    raise ValueError(best)
ck = r / "train" / best
api = HfApi()
user = os.environ["HF_NAMESPACE"]
if api.whoami()["name"] != user:
    raise RuntimeError("Unexpected HF identity. Check HF_HOME.")
slug = os.getenv("SLUG", "Alpamayo2-Edge-Comma2k19-Expert")
if not slug.replace("-", "").replace("_", "").isalnum():
    raise ValueError("Invalid SLUG")
ids = {"dataset": user + "/" + slug + "-data", "model": user + "/" + slug}
statefile = r / (slug + "-publication.json")
state = load(statefile) if statefile.exists() else {}
for kind, repo in ids.items():
    if kind in state:
        if (
            state[kind]["id"] != repo
            or not api.repo_info(repo_id=repo, repo_type=kind).private
        ):
            raise RuntimeError("Publication state or privacy changed")
    elif api.repo_exists(repo_id=repo, repo_type=kind):
        raise RuntimeError(f"{repo} already exists. Select a fresh SLUG.")
fresh = Path(tempfile.mkdtemp(prefix="hub-check-", dir=r))
with tempfile.TemporaryDirectory(dir=r) as temp:
    ds = Path(temp) / "dataset"
    model = Path(temp) / "model"
    for folder in [ds, model]:
        folder.mkdir()
        for name in [
            "README.md",
            "train.sbatch",
            "LICENSE-comma2k19",
            "run.sh",
            "prepare.py",
            "check_sample.py",
            "expert_guard.py",
            "comma_edge.py",
            "release.py",
        ]:
            place(project / name, folder / "code" / name)
        for name in [
            "capture.py",
            "finish.sh",
            "report.py",
            "hub.py",
            "check.py",
            "README.md",
        ]:
            place(tools / name, folder / "code/finish" / name)
    for name, (_, sha) in manifest["files"].items():
        p = Path(name)
        if (
            len(p.parts) != 2
            or p.parts[0] not in ["train", "validation"]
            or p.suffix != ".parquet"
        ):
            raise ValueError(name)
        if digest(r / "data" / name) != sha:
            raise ValueError("Dataset changed: " + name)
        place(r / "data" / name, ds / name)
    for name in ["manifest.json", "LICENSE"]:
        place(r / "data" / name, ds / name)
    (ds / "README.md").write_text(f"""---
license: mit
configs:
- config_name: default
  data_files:
  - split: train
    path: train/*.parquet
  - split: validation
    path: validation/*.parquet
---
# comma2k19 front-camera trajectory windows

Derived from [{manifest["source"]}](https://huggingface.co/datasets/{manifest["source"]}) at {manifest["revision"]}. Copyright 2018 comma.ai. See LICENSE.
The conversion resamples poses and re-encodes images. Each row contains five JPEG byte strings, timestamps in microseconds and 84 poses in metres with rotation matrices. The first 20 poses contain history through index 19. The last 64 are future targets at 10 Hz. Coordinates point forward, left and up in the anchor body frame.

{sum(v[0] for k, v in manifest["files"].items() if k.startswith("train/"))} training and {scores["validation_examples"]} validation windows come from separate recording IDs. Windows may overlap within a split. Route overlap is possible. The converter filters stationary and ambiguous motion. Camera poses approximate vehicle motion. Images may contain identifying details. Keep access restricted.
""")
    if not list(ck.glob("*.safetensors")):
        raise ValueError("No model weights")
    for p in list(ck.glob("*.safetensors")) + list(ck.glob("*.safetensors.index.json")):
        place(p, model / p.name)
    for name in [
        "config.json",
        "generation_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "LICENSE",
    ]:
        src = ck / name
        if name != "config.json" and not src.is_file():
            src = r / "base" / name
        place(src, model / name)
    place(r / "base/README.md", model / "UPSTREAM.md")
    for name in ["train_results.json", "expert_run.json"]:
        place(r / "train" / name, model / name)
    for name in ["summary.md", "loss.csv", "per_seed.csv", "metrics.png", "scenes.png"]:
        place(r / "report" / name, model / name)
    place(r / "scores.json", model / "scores.json")
    (model / "README.md").write_text(
        f"""---
base_model: nvidia/Alpamayo2-Edge
license: openmdw-1.1
datasets:
- {ids["dataset"]}
---
"""
        + (r / "report/summary.md").read_text()
        + """
## Reproduction

Modified from NVIDIA Alpamayo2-Edge b92b6aa326bd3e2235db28f248ad5a30b5890e64 with NVlabs/alpamayo-recipes 1f940006d8d875cc3ab50f113ad1afe111b6e51a. See LICENSE and UPSTREAM.md. This full checkpoint includes an unchanged vision-language model and a fine-tuned action expert. Use the NVIDIA trajectory evaluator with code/comma_edge.py and the configuration in code/finish/finish.sh. The task uses one camera without navigation or reasoning prompts. Offline research only.
"""
    )
    for kind, repo in ids.items():
        src = ds if kind == "dataset" else model
        hashes = {
            str(p.relative_to(src)): digest(p) for p in src.rglob("*") if p.is_file()
        }
        if kind not in state:
            print(
                api.create_repo(
                    repo_id=repo, repo_type=kind, private=True, exist_ok=False
                )
            )
            state[kind] = {"id": repo, "hashes": hashes}
            save(statefile, state)
        entry = state[kind]
        if entry["hashes"] != hashes:
            raise RuntimeError("Local files changed. Use a fresh SLUG.")
        if not entry.get("sha"):
            commit = api.upload_folder(repo_id=repo, repo_type=kind, folder_path=src)
            entry["sha"] = commit.oid
            save(statefile, state)
        dst = fresh / ("data" if kind == "dataset" else "model")
        snapshot_download(
            repo_id=repo,
            repo_type=kind,
            revision=entry["sha"],
            local_dir=dst,
            cache_dir=fresh / "cache",
        )
        for name, sha in hashes.items():
            if digest(dst / name) != sha:
                raise RuntimeError("Hash mismatch: " + name)
        print("Verified", repo, entry["sha"])
save(
    fresh / "published.json",
    {k: {"id": v["id"], "sha": v["sha"]} for k, v in state.items()},
)
(r / "downloaded-path").write_text(str(fresh))
