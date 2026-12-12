# Experiment commands

Run from the repository root.

## Inpainting training

The 3090 presets expect an FP16 Stable Diffusion Inpainting snapshot at
`.cache/models/stable-diffusion-inpainting`. Batch size is per GPU.

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config configs/train-8x3090.yml --data-dir data --output-dir outputs/8x3090
```

Use `configs/train-3090-smoke.yml` for a short run or `configs/train-8x3090-1h.yml`
for 22 epochs. Install `wandb` and pass `--wandb` to log a run.

## JPEG evaluation

This evaluates the masked inpainting model, not the FLUX trainer. Install
`scikit-image` and OpenCV if using a package-only environment.

```bash
python scripts/evaluate_jpeg.py --checkpoint checkpoints/diffvax_trained.pth \
  --jpeg-qualities 95 85 75 50 --output-dir outputs/jpeg_eval
```

The evaluator compares protected and clean inputs at the same JPEG quality and
includes an uncompressed control. Use `--attack-model` for a local inpainting snapshot.

## Mask-free FLUX.2 klein

Follow the [FLUX setup](../README.md#mask-free-flux2) first. `--flux-model` can point
to a local FLUX.2 klein 4B base snapshot. Use the same model and revision for
training and evaluation. The shell presets under `scripts/` may need local
model paths, GPU IDs, or W&B settings changed before launch.

### Paired edit evaluation

Run a clean preflight, train on the four fixed UltraEdit cases, then run the
paired evaluation in the same output directory:

```bash
uv run --with scikit-image python scripts/evaluate_mask_free.py \
  --clean-only --output-dir outputs/overfit/eval
uv run python scripts/train_mask_free.py --cases configs/mask-free-overfit.json \
  --steps 80 --output-dir outputs/overfit/train
uv run --with scikit-image python scripts/evaluate_mask_free.py \
  --training-dir outputs/overfit/train --output-dir outputs/overfit/eval
```

Judge edit suppression only on pairs where the clean edit succeeds. The evaluator
uses 24-step FLUX edits with matched seeds and reports input SSIM and PSNR separately.

### Distributed preflight

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 uv run torchrun --standalone --nproc-per-node=8 \
  scripts/train_mask_free.py --output-dir outputs/mask_free_ddp_smoke \
  --steps 20 --samples 160 --text-device cuda
```

If the GPU text encoder does not fit, use `--text-device cpu`. Batch size is per
GPU. The smoke run logs editor gradients, weight updates, memory, and step time.

### Pico-Banana benchmarks

Build a validation split excluding the manifests for both checkpoints. Set
`FINAL` and `PARENT` to their training output directories. The fidelity benchmark
needs `scikit-image`; the edit benchmark also needs OpenCV, `open_clip_torch`,
`phasepack`, and local OpenCLIP ViT-B-32 `laion2b_s34b_b79k` weights (`CLIP_WEIGHTS`).
Run the commands in the FLUX environment with those dependencies installed.

```bash
python scripts/build_pico_banana.py --output-dir data/pico_fidelity_val1k \
  --train 0 --validation 1000 --seed 2026 \
  --exclude-manifest "$FINAL/training_rows.jsonl" \
  --exclude-manifest "$PARENT/training_rows.jsonl"
python scripts/benchmark_pico_banana_fidelity.py --data-dir data/pico_fidelity_val1k \
  --training-dir "$FINAL" --baseline-dir "$PARENT" --output-dir outputs/pico_fidelity
python scripts/benchmark_pico_banana_paper.py --data-dir data/pico_fidelity_val1k \
  --training-dir "$FINAL" --exclude-manifest "$PARENT/training_rows.jsonl" \
  --clip-weights "$CLIP_WEIGHTS" --output-dir outputs/pico_edits --shard 0
```

For parallel evaluation, use one process per GPU with distinct `--shard` values
and a common `--shards N`, then rerun with `--summarize` instead of `--shard`.
The edit benchmark adapts Table 1 to mask-free FLUX; it does not reproduce the
paper's inpainting results.
