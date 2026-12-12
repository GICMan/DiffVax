#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ $# != 1 || -z ${1:-} ]]; then
  printf 'Usage: bash %s OUTPUT_DIR\n' "$0" >&2
  exit 2
fi
out=$1
if [[ -d "$out" && -n $(ls -A -- "$out") ]]; then
  printf 'Output directory must be new or empty: %s\n' "$out" >&2
  exit 2
fi
if [[ -n $(nvidia-smi -i 0,1,2,3,4,5,6,7 --query-compute-apps=pid --format=csv,noheader,nounits) ]]; then
  printf 'All eight GPUs must be idle before launch.\n' >&2
  exit 1
fi
mkdir -p -- "$out"
trap 'printf "%s\n" "$?" > "$out/run.exit"' EXIT

export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=online WANDB_ENTITY=cassel-rochester-institute-of-technology
opts=(--flux-model /tmp/diffvax-flux2-klein-base-4b-2899564
      --flux-revision a3b4f4849157f664bdbc776fd7453c2783562f4d
      --init-checkpoint outputs/mask_free_overfit_4step_spaced/train/initial_diffvax.pth
      --samples 5000 --size 512 --seed 5 --text-device cuda
      --edit-objective orthogonal-latent --denoise-steps 4 --latent-norm-weight 2
      --epsilon-px 8 --fidelity-weight 5 --lr 1e-4 --epoch-preview-samples 3
      --orthogonal-every-step)

printf 'Starting single-GPU backward smoke test; see %s/smoke.log\n' "$out"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_mask_free.py "${opts[@]}" \
  --steps 1 --output-dir "$out/smoke" > "$out/smoke.log" 2>&1

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
train=(.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=8
       scripts/train_mask_free.py "${opts[@]}")
printf 'Starting 20-update DDP preflight; see %s/preflight.log\n' "$out"
"${train[@]}" --steps 20 --output-dir "$out/preflight" > "$out/preflight.log" 2>&1
printf 'Preflight passed. Starting training; see %s/train.log\n' "$out"
"${train[@]}" --steps 12000 --max-seconds 35700 --checkpoint-every-seconds 900 \
  --wandb --wandb-project diffvax --wandb-run-name "${out##*/}" \
  --output-dir "$out/train" > "$out/train.log" 2>&1
printf 'Training finished.\n'
