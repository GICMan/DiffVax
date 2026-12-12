#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ $# -lt 2 || -z ${1:-} || ! ${2:-} =~ ^[1-9][0-9]*$ ]]; then
  printf 'Usage: bash %s OUTPUT_DIR STEPS [trainer options]\n' "$0" >&2
  exit 2
fi
output_dir=$1
steps=$2
shift 2

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" PYTHONUNBUFFERED=1
exec "${PYTHON:-.venv/bin/python}" -m torch.distributed.run --standalone --nproc-per-node=8 \
  scripts/train_mask_free.py "$@" --output-dir "$output_dir" --steps "$steps" \
  --samples 25000 --size 512 --seed 5 --text-device cuda \
  --edit-objective orthogonal-latent --latent-norm-weight 2 --denoise-steps 4 \
  --epsilon-px 8 --fidelity-weight 5 --lr 1e-4 \
  --checkpoint-every-seconds 900 --epoch-preview-samples 3 --wandb
