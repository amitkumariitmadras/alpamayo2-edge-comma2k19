# Alpamayo 2 Edge on comma2k19

Fine-tune the continuous action expert of [NVIDIA Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) on front-camera driving sequences. The vision-language backbone stays frozen. The pipeline prepares data, trains on a single GPU, compares checkpoints, plots trajectories and optionally publishes a verified Hugging Face release.

[Model weights](https://huggingface.co/amitkumariitm/Alpamayo2-Edge-Comma2k19-Expert) · [Processed data](https://huggingface.co/datasets/amitkumariitm/Alpamayo2-Edge-Comma2k19-Expert-data) · [Scores](https://huggingface.co/amitkumariitm/Alpamayo2-Edge-Comma2k19-Expert/blob/main/scores.json) · [Example trajectories](https://huggingface.co/amitkumariitm/Alpamayo2-Edge-Comma2k19-Expert/blob/main/scenes.png)

## Reference experiment

On 182 validation windows from four drive IDs, checkpoint 294 reduced mean minADE@6 by **25.28%** relative to the base checkpoint. One NVIDIA L40S completed training in 16 minutes 57 seconds with 13.28 GiB peak allocated GPU memory. Only 198.77 million of 2.65 billion parameters were trainable.

| Checkpoint | Validation loss | minADE@6 (m) ↓ |
| --- | ---: | ---: |
| Base | — | 3.8631 |
| 98 | 0.2258 | 3.1668 |
| 196 | 0.2177 | 2.9055 |
| 294 | 0.2167 | **2.8865** |

![Training loss, validation loss and trajectory error](https://huggingface.co/amitkumariitm/Alpamayo2-Edge-Comma2k19-Expert/resolve/b4481caf597c558e6fae928046c191c3cee6bd39/metrics.png)

Each candidate's error is the mean XY distance from the recorded path over 64 future waypoints at 10 Hz. The metric takes the lowest error of six candidates per window and averages across windows and seeds 42 and 43. A single constant-velocity extrapolation scored 6.1400 m ADE. That baseline has no best-of-six advantage.

**Scope.** This is an offline trajectory-only experiment. The same validation split determined the winning checkpoint and reported score. Windows overlap, nearby routes can recur and motion filters affect which scenes are included. These results do not establish independent test performance or driving safety. Navigation and reasoning are outside this experiment.

## Reproduce the run

Use Linux, Bash, Git, uv, a BF16-capable NVIDIA GPU, a compatible driver, CUDA 12.8 development tools and around 200 GB free disk for the trial. Setup uses Python 3.12 and the [pinned NVIDIA recipe](https://github.com/NVlabs/alpamayo-recipes/tree/1f940006d8d875cc3ab50f113ad1afe111b6e51a/recipes/alpamayo2edge_sft) with its locked dependencies. This repository contains the adapter and launch scripts. It downloads the upstream trainer during setup.

### 1. Prepare the model and data

Run in the repository root. Keep the same exports in subsequent shells. Use a fresh, absolute RUN path without spaces.

```bash
export RUN="$PWD/experiment"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
bash run.sh cpu-setup
SEGMENTS=30 CHUNKS=1 bash run.sh prepare
```

This selects up to 30 training and seven validation segments from a full source ZIP. The reference run produced 780 and 182 windows respectively. Use SEGMENTS=2 for a small test. A different CHUNKS selection can change the split. Use a fresh RUN when changing inputs. If download authentication is necessary, run `bash run.sh login` after CPU setup.

The converter samples five frames near −2, −1, −0.5, −0.1 and 0 seconds, then expresses 20 history and 64 future poses in the anchor frame. It checks quaternion direction against observed motion, rejects ambiguous segments and groups recordings before window sampling. Camera poses approximate vehicle motion. Parquet files and their checksums are stored in `$RUN/data`.

### 2. Train and evaluate on one GPU

```bash
bash run.sh setup
bash run.sh smoke
EPOCHS=3 ACCUM=8 bash run.sh train
bash run.sh benchmark
cat "$RUN/report/summary.md"
```

The two-step smoke test checks the optimizer, frozen backbone, expert gradients and memory without saving new weights. Full training uses BF16 compute, FP32 parameters, AdamW, microbatch one and a peak expert LR of 1.4e-5. To resume an interrupted run before benchmarking, use `bash run.sh resume` with the same settings. Three checkpoints are retained.

### Slurm alternative

Set your site's SBATCH_ACCOUNT, SBATCH_PARTITION, SBATCH_QOS and SBATCH_GRES as appropriate. Run setup and smoke inside a GPU allocation. From the repository root, submit training with `sbatch train.sbatch`. Once training completes, use `bash finish/finish.sh submit` for evaluation. Keep RUN on shared storage. Slurm selects the visible device.

### 3. Review and optionally publish

Review `$RUN/report`, `scores.json` and `comparison.json` under RUN. The report includes training metrics, per-seed scores, front-camera images and top-down trajectories. The evaluator checks generated coordinates against recorded scores. Benchmarking and training never publish anything.

To publish, log in with a Hugging Face token that can create private repositories. Set HF_NAMESPACE to your personal username and SLUG to an unused repository name. Review the imagery for identifying information before sharing.

```bash
bash run.sh login
export HF_NAMESPACE=your_username
export SLUG=your-experiment
bash run.sh upload
```

The uploader creates private model and dataset repositories, downloads both at their committed revisions, verifies file hashes and runs one offline inference. The uploaded checkpoint is the best tuned candidate even when the base wins. See [release details](finish/README.md) for retries and Slurm publication.

## Verification and attribution

- For a CPU check on a local comma2k19 segment containing video.hevc and global_pose/, run `"$RUN/prep-venv/bin/python" check_sample.py /path/to/segment`.
- [comma2k19](https://github.com/commaai/comma2k19) is credited in [LICENSE-comma2k19](LICENSE-comma2k19). This notice applies to the source dataset.
- The [NVIDIA training code](https://github.com/NVlabs/alpamayo-recipes) and [model weights](https://huggingface.co/nvidia/Alpamayo2-Edge/blob/main/LICENSE) have separate upstream terms.
- The original runs used site-specific scripts. The launchers here generalize paths, account settings, checkpoint discovery and sample counts. The original published release remains pinned on Hugging Face.
