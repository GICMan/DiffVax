#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $# != 1 ]]; then
  printf 'Usage: bash %s RUN_DIR\n' "$0" >&2
  exit 2
fi
out=$1
mkdir -p -- "$out"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/run.exit"' EXIT
if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) ]]; then
  printf 'GPUs are busy; not starting.\n' >&2
  exit 1
fi
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 WANDB_MODE=online
export WANDB_ENTITY="${WANDB_ENTITY:-cassel-rochester-institute-of-technology}"
python=${PYTHON:-.venv/bin/python}
samples=500
world_size=8
epochs=6
steps=$((epochs * ((samples + world_size - 1) / world_size)))
args=(scripts/train_mask_free.py
  --samples "$samples" --pad-last-batch --batch-size 1 --seed 5 --size 512
  --flux-model /tmp/diffvax-flux2-klein-base-4b-2899564
  --flux-revision a3b4f4849157f664bdbc776fd7453c2783562f4d --text-device cuda
  --edit-objective attention-only --denoise-steps 4
  --epsilon-px 8 --fidelity-weight 5 --lr 1e-4
  --attention-weight 1.703726 --attention-uniform-weight 1
  --attention-alpha 0.50 --attention-warmup 128
  --attention-queries 32 --attention-blocks-per-step 3)
printf 'Checking isolated attention gradients from random initialization.\n'
CUDA_VISIBLE_DEVICES=0 "$python" "${args[@]}" --attention-gradient-check \
  --output-dir "$out/smoke" --steps 1 > "$out/smoke.log" 2>&1
printf 'Smoke passed; starting six epochs from random initialization.\n'
"$python" -m torch.distributed.run --standalone --nproc-per-node="$world_size" \
  "${args[@]}" --output-dir "$out/train" --steps "$steps" \
  --checkpoint-every-seconds 180 --epoch-preview-samples 3 \
  --wandb --wandb-project diffvax --wandb-run-name "${out##*/}"
