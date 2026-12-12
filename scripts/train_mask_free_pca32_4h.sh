#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $# != 1 || -z ${1:-} ]]; then
  printf 'Usage: bash %s NEW_OUTPUT_DIR\n' "$0" >&2
  exit 2
fi
out=$1
if [[ -d "$out" && -n $(ls -A -- "$out") ]]; then
  printf 'Output directory must be new or empty: %s\n' "$out" >&2
  exit 2
fi
mkdir -p -- "$out"
trap 'printf "%s\n" "$?" > "$out/run.exit"' EXIT
note() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
check_gpus() {
  local processes memory
  processes=$(nvidia-smi -i 4,5,6,7 --query-compute-apps=pid --format=csv,noheader,nounits)
  memory=$(nvidia-smi -i 4,5,6,7 --query-gpu=memory.used --format=csv,noheader,nounits)
  if [[ -n "$processes" ]] || ! awk '($1 > 128) { busy=1 } END { exit (NR != 4 || busy) }' <<< "$memory"; then
    note 'At least one of physical GPUs 4–7 is busy; not launching.'
    exit 1
  fi
}
check_gpus
gpus=$(nvidia-smi -i 4,5,6,7 --query-gpu=uuid --format=csv,noheader | paste -sd,)
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=online
export WANDB_ENTITY=${WANDB_ENTITY:-cassel-rochester-institute-of-technology}
py=.venv/bin/python
samples=5000
world_size=4
steps_per_epoch=$((samples / world_size))
basis=${DIFFVAX_PCA_ARTIFACT:-outputs/mask_free_pca32_pilot/bases.pt}
fidelity=${DIFFVAX_FIDELITY_WEIGHT:-5}
fixed_epochs=${DIFFVAX_FIXED_EPOCHS:-0}
if [[ ! $fixed_epochs =~ ^(0|[1-9][0-9]*)$ ]]; then
  note 'DIFFVAX_FIXED_EPOCHS must be a nonnegative integer (0 means estimate).'
  exit 2
fi
opts=(--flux-model /tmp/diffvax-flux2-klein-base-4b-2899564
      --flux-revision a3b4f4849157f664bdbc776fd7453c2783562f4d
      --init-checkpoint outputs/mask_free_overfit_4step_spaced/train/initial_diffvax.pth
      --samples "$samples" --size 512 --seed 5 --text-device cuda --batch-size 1
      --edit-objective subspace-orthogonal-latent --denoise-steps 4
      --subspace-artifact "$basis" --subspace-basis pca
      --epsilon-px 8 --lr 1e-4)
sha256sum "$basis" > "$out/basis.sha256"
printf '%s\n' "$gpus" > "$out/gpu_uuids.txt"

note 'Starting single-GPU smoke on physical GPU 4 with norm and fidelity weights zero.'
CUDA_VISIBLE_DEVICES=${gpus%%,*} "$py" scripts/train_mask_free.py "${opts[@]}" \
  --latent-norm-weight 0 --fidelity-weight 0 --steps 1 --output-dir "$out/smoke" \
  > "$out/smoke.log" 2>&1

check_gpus
export CUDA_VISIBLE_DEVICES=$gpus
train=("$py" -m torch.distributed.run --standalone --nproc-per-node="$world_size"
       scripts/train_mask_free.py "${opts[@]}" --latent-norm-weight 2 --fidelity-weight "$fidelity")
note 'Starting 24-update DDP preflight on physical GPUs 4–7.'
"${train[@]}" --steps 24 --output-dir "$out/preflight" > "$out/preflight.log" 2>&1

"$py" - "$out" "$steps_per_epoch" "$fixed_epochs" "$basis" "$fidelity" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

out, steps_per_epoch = Path(sys.argv[1]), int(sys.argv[2])
with (out / 'preflight' / 'steps.jsonl').open() as file:
    steps = [json.loads(line) for line in file]
assert len(steps) == 24
seconds_per_step = mean(row['seconds'] for row in steps[4:])
target_seconds = 4 * 3600
startup_seconds = 60
preview_seconds = 60  # Allow time for the validation renders at each epoch.
epoch_seconds = steps_per_epoch * seconds_per_step + preview_seconds
fixed_epochs = int(sys.argv[3])
epochs = fixed_epochs or min(range(1, 16), key=lambda n: abs(startup_seconds + n * epoch_seconds - target_seconds))
plan = dict(physical_gpus=[4, 5, 6, 7], target_seconds=target_seconds,
            fixed_epochs=bool(fixed_epochs), basis=sys.argv[4], fidelity_weight=float(sys.argv[5]),
            preflight_seconds_per_step=seconds_per_step, steps_per_epoch=steps_per_epoch,
            epochs=epochs, steps=epochs * steps_per_epoch,
            estimated_seconds=startup_seconds + epochs * epoch_seconds,
            preview_seconds_per_epoch=preview_seconds)
(out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
print(json.dumps(plan))
PY
steps=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["steps"])' "$out/plan.json")
check_gpus
note "Launching $steps updates ($((steps / steps_per_epoch)) whole epochs); no time-based stop."
"${train[@]}" --steps "$steps" --checkpoint-every-seconds 900 --epoch-preview-samples 3 \
  --wandb --wandb-project diffvax --wandb-run-name "${out##*/}" --output-dir "$out/train" \
  > "$out/train.log" 2>&1
note 'Training finished.'
