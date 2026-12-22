# Evaluation and release

Run from the project root with the same RUN as training. The finish launcher uses the pinned recipe virtual environment and the compute node's GPU. See the root README for setup.

- `bash finish/finish.sh submit` schedules benchmark and reporting only.
- `bash finish/finish.sh publish` schedules private publication of a completed report and a fresh download check.
- `bash finish/finish.sh all` schedules both. It uploads the best tuned checkpoint even if the original model wins.

For a single GPU outside Slurm, use `local` in place of `submit` or `local-publish` in place of `publish`. Use Linux with Bash and flock. Set SBATCH_ACCOUNT, SBATCH_PARTITION, SBATCH_QOS and SBATCH_GRES if needed.

Each run saved under final-eval records six candidates per window, the target and the NVIDIA score. A done file caches a finished seed. Retry the same mode after a timeout. Keep RUN and the checkpoint paths unchanged. Start a fresh run for changes to the split, model or evaluation settings.

The report includes scenes with real video frames. Review these and the source data terms before sharing. Publishing requires HF_NAMESPACE matching your authenticated personal account and a write token. Set SLUG to an unused name. Repositories are private. The publication state file records both commit IDs and file digests. A retry can continue the same unchanged upload. The offline check uses one example, a new download directory and the installed evaluation code.
