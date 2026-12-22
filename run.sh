#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export RUN=${RUN:-"$HERE/experiment"}
[[ "$RUN" =~ ^/[a-zA-Z0-9_./-]+$ ]] || { echo "Use an absolute RUN without spaces or special characters"; exit 1; }
mkdir -p "$RUN"
repo=$RUN/recipes
sft=$repo/recipes/alpamayo2edge_sft
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}

export PYTHONPATH="$HERE:${PYTHONPATH:-}"
export BASE_REV=b92b6aa326bd3e2235db28f248ad5a30b5890e64
export RECIPE_REV=1f940006d8d875cc3ab50f113ad1afe111b6e51a
stage=${1:-help}
if [[ $stage == help ]]; then
  echo 'bash run.sh cpu-setup | login | prepare | setup | smoke | train | resume | benchmark | upload'
  exit 0
fi
cpu="$RUN/prep-venv"
case "$stage" in
  cpu-setup)
    if [[ ! -x "$cpu/bin/python" ]]; then uv venv --python 3.12 "$cpu"; fi
    uv pip install --python "$cpu/bin/python" --only-binary=:all: 'av>=16,<20' 'numpy>=2,<3' 'scipy>=1.16,<2' 'pillow>=12,<14' 'pyarrow>=20,<28' 'huggingface-hub>=1,<2'
    "$cpu/bin/python" -c 'import prepare, huggingface_hub; print("CPU tools ready")'
    uv pip freeze --python "$cpu/bin/python" > "$RUN/prep-versions.txt"
    exit ;;
  login|prepare)
    if [[ ! -x "$cpu/bin/hf" ]]; then echo 'Run bash run.sh cpu-setup first'; exit 1; fi
    if [[ $stage == login ]]; then exec "$cpu/bin/hf" auth login --force; fi
    if [[ ! -f "$RUN/data/manifest.json" ]]; then
      "$cpu/bin/python" "$HERE/prepare.py"
    else
      echo "Keeping prepared data in $RUN/data. Use a fresh RUN to change the selection."
    fi
    "$cpu/bin/hf" download nvidia/Alpamayo2-Edge --revision "$BASE_REV" --local-dir "$RUN/base"
    echo "Preparation complete in $RUN"
    exit ;;
esac
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || { echo 'Set GPU to one device index'; exit 1; }
if [[ $stage == setup ]]; then
  nvcc --version
  if [[ ! -d "$repo/.git" ]]; then git clone https://github.com/NVlabs/alpamayo-recipes.git "$repo"; fi
  git -C "$repo" checkout --detach "$RECIPE_REV"
  cd "$sft"
  uv sync --locked --python 3.12
  . .venv/bin/activate
  python - <<'PY'
import torch, deepspeed, comma_edge, expert_guard
import alpamayo2edge_sft.train_hf, alpamayo2edge_sft.evaluate_hf
assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory/2**30, "GiB")
PY
  exit
fi
cd "$sft"
. .venv/bin/activate
args=(--config-path pkg://alpamayo2edge_sft/configs)
data=("driving.data_root=$RUN/data" "driving.split_manifest=$RUN/data/manifest.json"
  driving.train._target_=comma_edge.CommaEdge driving.val._target_=comma_edge.CommaEdge
  trainer.report_to=none "trainer.dataloader_num_workers=${WORKERS:-0}"
  model.training_stage=expert trainer.deepspeed=null trainer.gradient_checkpointing=false
  trainer.per_device_train_batch_size=1 trainer.per_device_eval_batch_size=1
  trainer.bf16=true trainer.gradient_norm_algorithm=engine)
case "$stage" in
  smoke|train|resume)
    out="$RUN/train"
    opts=(+callbacks.guard._target_=expert_guard.ExpertGuard +trainer.prediction_loss_only=true
          trainer.logging_steps=1 trainer.eval_on_start=false
          "trainer.gradient_accumulation_steps=${ACCUM:-8}" "trainer.num_train_epochs=${EPOCHS:-3}")
    if [[ $stage == smoke ]]; then
      out=$(mktemp -d "$RUN/smoke.XXXXXX")
      opts+=(trainer.max_steps=2 trainer.save_strategy=no trainer.eval_strategy=no)
    elif [[ $stage == resume ]]; then
      last=$(find "$out" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -1)
      [[ -f "$last/optimizer.pt" && ! -d "$RUN/eval" ]] || { echo 'Need an unbenchmarked resumable checkpoint'; exit 1; }
      opts+=("trainer.resume_from_checkpoint=$last")
    else
      mkdir "$out"
    fi
    python -m alpamayo2edge_sft.train_hf "${args[@]}" --config-name sft_joint_once \
      "${data[@]}" "${opts[@]}" "model.pretrained_model_name_or_path=$RUN/base" "paths.output_dir=$out"
    cat "$out/expert_run.json"; echo ;;
  benchmark) exec bash "$HERE/finish/finish.sh" local ;;
  upload) exec bash "$HERE/finish/finish.sh" local-publish ;;
  *) echo 'See bash run.sh help'; exit 1 ;;
esac
