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
  processes=$(nvidia-smi -i 5,6,7 --query-compute-apps=pid --format=csv,noheader,nounits)
  memory=$(nvidia-smi -i 5,6,7 --query-gpu=memory.used --format=csv,noheader,nounits)
  if [[ -n "$processes" ]] || ! awk '($1 > 128) { busy=1 } END { exit (NR != 3 || busy) }' <<< "$memory"; then
    note 'At least one of physical GPUs 5–7 is busy; not launching.'
    exit 1
  fi
}
check_gpus
gpus=$(nvidia-smi -i 5,6,7 --query-gpu=uuid --format=csv,noheader | paste -sd,)
printf '%s\n' "$gpus" > "$out/gpu_uuids.txt"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=online WANDB_ENTITY=${WANDB_ENTITY:-cassel-rochester-institute-of-technology}
py=.venv/bin/python
opts=(--flux-model /tmp/diffvax-flux2-klein-base-4b-2899564
      --flux-revision a3b4f4849157f664bdbc776fd7453c2783562f4d
      --init-checkpoint outputs/mask_free_overfit_4step_spaced/train/initial_diffvax.pth
      --samples 5000 --size 512 --seed 5 --text-device cuda --batch-size 1 --pad-last-batch
      --edit-objective orthogonal-clean-edit --denoise-steps 4 --epsilon-px 8 --lr 1e-4)

note 'Starting single-GPU smoke (physical GPU 5), with paired cosine as the only loss.'
CUDA_VISIBLE_DEVICES=${gpus%%,*} "$py" scripts/train_mask_free.py "${opts[@]}" \
  --latent-norm-weight 0 --fidelity-weight 0 --steps 1 --output-dir "$out/smoke" \
  > "$out/smoke.log" 2>&1

check_gpus
export CUDA_VISIBLE_DEVICES=$gpus
train=("$py" -m torch.distributed.run --standalone --nproc-per-node=3
       scripts/train_mask_free.py "${opts[@]}" --latent-norm-weight 2 --fidelity-weight 5)
note 'Starting 20-update DDP preflight on physical GPUs 5–7.'
"${train[@]}" --steps 20 --output-dir "$out/preflight" > "$out/preflight.log" 2>&1

"$py" - "$out" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

out = Path(sys.argv[1])
pre = out / 'preflight'
steps = [json.loads(line) for line in (pre / 'steps.jsonl').read_text().splitlines()]
summary = json.loads((pre / 'summary.json').read_text())
assert len(steps) == 20
seconds_per_step = mean(row['seconds'] for row in steps[4:])
steps_per_epoch = summary['steps_per_epoch']
target_seconds, max_steps = 35700, 12000
# Include model startup, W&B and previews; choose a whole-epoch budget near the original cap.
epoch_seconds = steps_per_epoch * seconds_per_step + 60
possible = range(1, max_steps // steps_per_epoch + 1)
epochs = min(possible, key=lambda n: abs(60 + n * epoch_seconds - target_seconds))
plan = dict(physical_gpus=[5, 6, 7], target_seconds=target_seconds,
            estimated_seconds=60 + epochs * epoch_seconds,
            preflight_seconds_per_step=seconds_per_step, global_batch_size=3,
            steps_per_epoch=steps_per_epoch, epochs=epochs, steps=epochs * steps_per_epoch,
            examples_seen=epochs * steps_per_epoch * 3, training_rows=summary['samples'],
            padding_per_epoch=summary['padding_per_epoch'], wandb_step_metric='examples_seen')
(out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
print(json.dumps(plan))
PY
steps=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["steps"])' "$out/plan.json")
check_gpus
note "Launching $steps updates (whole epochs); W&B x-axis: examples_seen."
"${train[@]}" --steps "$steps" --checkpoint-every-seconds 900 --epoch-preview-samples 3 \
  --wandb --wandb-project diffvax --wandb-run-name "${out##*/}" --output-dir "$out/train" \
  > "$out/train.log" 2>&1
note 'Training finished.'
