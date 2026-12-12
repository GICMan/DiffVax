#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ $# != 2 || -z $1 || -z $2 ]]; then
  printf 'Usage: bash %s DATA_DIR OUTPUT_DIR\n' "$0" >&2
  exit 2
fi
data=$1
out=${2%/}
py=${PYTHON:-.venv/bin/python}
model=${FLUX_SNAPSHOT:-/tmp/diffvax-flux2-klein-base-4b-2899564}
init=${INIT_CHECKPOINT:-outputs/mask_free_overfit_4step_spaced/train/initial_diffvax.pth}
[[ -f "$model/model_index.json" && -f "$init" ]] || {
  printf 'The local FLUX_SNAPSHOT or INIT_CHECKPOINT is missing.\n' >&2
  exit 1
}
mkdir -p -- "$out"
if [[ -e "$out/run.exit" || -e "$out/smoke" || -e "$out/preflight" || -e "$out/train" ]]; then
  printf 'Use a fresh training output directory: %s\n' "$out" >&2
  exit 2
fi
trap 'printf "%s\n" "$?" > "$out/run.exit"' EXIT

"$py" - "$data" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = json.loads((root / "build_summary.json").read_text())
assert summary["counts"]["train"] == 5000 and summary["counts"]["validation"] >= 3
seen = set()
for split, count in summary["counts"].items():
    manifest = (root / split / "metadata.jsonl").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == summary["split_manifest_sha256"][split]
    rows = [json.loads(line) for line in manifest.splitlines()]
    assert len(rows) == count
    for row in rows:
        digest = row["source_sha256"]
        assert digest not in seen and row["edit_prompt"].strip()
        assert (root / split / row["file_name"]).is_file()
        seen.add(digest)
PY
cp -- "$data/build_summary.json" "$out/dataset.json"

# Use UUIDs so CUDA and nvidia-smi agree on device identity.
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
  [[ -n "$CUDA_VISIBLE_DEVICES" ]] || { echo 'CUDA_VISIBLE_DEVICES is empty.' >&2; exit 1; }
  devices=(-i "$CUDA_VISIBLE_DEVICES")
else
  devices=()
fi
gpu_list=$(nvidia-smi "${devices[@]}" --query-gpu=uuid --format=csv,noheader)
[[ -n "$gpu_list" ]] || { echo 'No GPUs found.' >&2; exit 1; }
mapfile -t gpu_uuids <<< "$gpu_list"
gpus=$(IFS=,; printf '%s' "${gpu_uuids[*]}")
printf '%s\n' "$gpu_list" > "$out/gpu_uuids.txt"
check_idle() {
  local active
  active=$(nvidia-smi -i "$gpus" --query-compute-apps=pid --format=csv,noheader,nounits)
  if [[ -n "$active" ]]; then
    printf 'Selected GPUs must be idle before launch. Active PIDs: %s\n' "$active" >&2
    exit 1
  fi
}
note() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=online WANDB_ENTITY=${WANDB_ENTITY:-cassel-rochester-institute-of-technology}
opts=(--data-dir "$data" --flux-model "$model"
      --flux-revision a3b4f4849157f664bdbc776fd7453c2783562f4d
      --init-checkpoint "$init" --samples 5000 --size 512 --seed 5 --text-device cuda
      --edit-objective orthogonal-latent --denoise-steps 4 --latent-norm-weight 2
      --epsilon-px 8 --lr 1e-4 --epoch-preview-samples 3)

check_idle
note "Starting single-GPU backward smoke with only the editor loss; see $out/smoke.log."
CUDA_VISIBLE_DEVICES=${gpu_uuids[0]} "$py" scripts/train_mask_free.py "${opts[@]}" \
  --fidelity-weight 0 --steps 1 --output-dir "$out/smoke" > "$out/smoke.log" 2>&1

check_idle
export CUDA_VISIBLE_DEVICES=$gpus
train=("$py" -m torch.distributed.run --standalone --nproc-per-node="${#gpu_uuids[@]}"
       scripts/train_mask_free.py "${opts[@]}" --fidelity-weight 5 --pad-last-batch)
note "Starting 20-update preflight on ${#gpu_uuids[@]} GPUs; see $out/preflight.log."
"${train[@]}" --steps 20 --output-dir "$out/preflight" > "$out/preflight.log" 2>&1

check_idle
note "Preflight passed. Starting W&B-tracked training; see $out/train.log."
"${train[@]}" --steps 12000 --max-seconds 35700 --checkpoint-every-seconds 900 \
  --wandb --wandb-project diffvax --wandb-run-name "${out##*/}" \
  --output-dir "$out/train" > "$out/train.log" 2>&1
note 'Training finished.'
