#!/bin/bash
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
export RUN=${RUN:-"$project/experiment"}
[[ "$RUN" =~ ^/[a-zA-Z0-9_./-]+$ ]] || exit 1
tools="$project/finish"
sft="$RUN/recipes/recipes/alpamayo2edge_sft"
export PYTHONPATH="$project:$tools:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset GPU
mkdir -p "$RUN/logs"
cd "$sft"
source .venv/bin/activate
mode=${1:-help}
case "$mode" in
  submit|all|publish)
    if [[ $mode == publish && ! -s "$RUN/report/summary.md" ]]; then echo 'Benchmark first'; exit 1; fi
    sbatch --gres="${SBATCH_GRES:-gpu:1}" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --time=06:00:00 --job-name=edge-final --output="$RUN/logs/finish-%j.log" --wrap="bash '$tools/finish.sh' worker '$mode'"
    exit ;;
  local) set -- worker submit ;;
  local-publish) set -- worker publish ;;
  worker) [[ -n "${SLURM_JOB_ID:-}" ]] || exit 1 ;;
  *) echo 'Use submit for benchmark and report, publish for private upload and verification, or all for both.'; exit 1 ;;
esac
exec 9>"$RUN/finish.lock"
flock -n 9 || { echo 'Another finish job is active'; exit 1; }
echo "Starting job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
test -f "$RUN/train/expert_run.json"
shopt -s nullglob
ckpts=("$RUN/train"/checkpoint-[0-9]*)
(( ${#ckpts[@]} > 0 ))
for path in "${ckpts[@]}"; do test -s "$path/config.json"; done
count=$(python -c 'import json,sys;print(sum(v[0] for k,v in json.load(open(sys.argv[1]))["files"].items() if k.startswith("validation/")))' "$RUN/data/manifest.json")
eval_one() {
  local model=$1 data=$2 seed=$3 out=$4 steps=$5
  python "$tools/capture.py" --config-path pkg://alpamayo2edge_sft/configs --config-name sft_eval_trajectory_once \
    "driving.data_root=$data" "driving.split_manifest=$data/manifest.json" \
    driving.train._target_=comma_edge.CommaEdge driving.val._target_=comma_edge.CommaEdge \
    trainer.report_to=none trainer.dataloader_num_workers=0 model.training_stage=expert \
    trainer.deepspeed=null trainer.gradient_checkpointing=false trainer.per_device_eval_batch_size=1 \
    trainer.bf16=true trainer.gradient_norm_algorithm=engine "evaluate.eval_ckpt=$model" \
    "seed=$seed" "paths.output_dir=$out" "evaluate.max_eval_steps=$steps" \
    evaluate.num_samples_per_forward=1 evaluate.num_traj_samples=6
}
if [[ "$2" != publish ]]; then
  compare=()
  for name in base "${ckpts[@]##*/}"; do
    if [[ "$name" == base ]]; then model="$RUN/base"; compare+=(--baseline)
    else model="$RUN/train/$name"; compare+=(--candidate "$name"); fi
    for seed in 42 43; do
      dir="$RUN/final-eval/$name/$seed"
      echo "Evaluating $name seed $seed at $(date)"
      if [[ ! -s "$dir/done" ]]; then
        mkdir -p "$dir"
        out=$(mktemp -d "$dir/attempt.XXXXXX")
        export SAVE_XY="$out/xy.jsonl"
        eval_one "$model" "$RUN/data" "$seed" "$out" -1
        mapfile -t files < <(find "$out" -name evaluation_protocol.json)
        [[ ${#files[@]} == 1 && $(wc -l < "$SAVE_XY") == "$count" ]]
        dest=$(dirname "${files[0]}")
        mv "$SAVE_XY" "$dest/xy.jsonl"
        echo "$dest" > "$dir/done"
      fi
      compare+=("$(cat "$dir/done")")
    done
  done
  python -m alpamayo2edge_sft.compare_evaluations "${compare[@]}" --means-only --output "$RUN/comparison.json"
  python "$project/release.py"
  python "$tools/report.py"
  cat "$RUN/report/summary.md"
fi
if [[ "$2" == publish || "$2" == all ]]; then
  python "$tools/hub.py"
  fresh=$(cat "$RUN/downloaded-path")
  export SAVE_XY="$fresh/xy.jsonl"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  eval_one "$fresh/model" "$fresh/data" 42 "$fresh/inference" 1
  python "$tools/check.py" "$fresh"
fi
echo "Finished successfully at $(date)"
