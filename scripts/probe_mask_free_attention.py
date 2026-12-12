#!/usr/bin/env python3
"""Measure first-step FLUX attention on saved, matched mask-free evaluation inputs."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image


def sampled_attention(query, key, image_tokens, queries):
    """Sample generated-token queries against all keys, using post-RoPE Q/K."""
    if query.shape != key.shape or query.ndim != 4 or query.shape[0] != 1:
        raise ValueError("Expected matching joint-attention Q/K with batch size 1")
    text_tokens = query.shape[1] - 2 * image_tokens
    if text_tokens < 1 or not 1 <= queries <= image_tokens:
        raise ValueError("Expected [text, generated image, single reference image]")
    generator = torch.Generator(device="cpu").manual_seed(0)
    indices = torch.randperm(image_tokens, generator=generator)[:queries].to(
        query.device
    )
    q = query[0, text_tokens + indices].transpose(0, 1).float()
    k = key[0].permute(1, 2, 0).float()
    logits = (q @ k) * (query.shape[-1] ** -0.5)
    full = logits.softmax(dim=-1)
    sections = [
        slice(0, text_tokens),
        slice(text_tokens, -image_tokens),
        slice(-image_tokens, None),
    ]
    masses = torch.stack([full[..., s].sum(dim=-1) for s in sections], dim=-1)
    # Renormalize within a region, separately from how much mass it receives.
    return (
        logits[..., sections[0]].softmax(-1),
        logits[..., sections[2]].softmax(-1),
        masses,
    )


def js_bits(a, b):
    mix = (a + b) * 0.5
    log_mix = mix.clamp_min(1e-30).log2()

    def kl(p):
        return (p * (p.clamp_min(1e-30).log2() - log_mix)).sum(-1)

    return float(((kl(a) + kl(b)) * 0.5).mean().clamp_min(0))


def compare(clean, candidate):
    names = ("text", "generated", "reference")
    return {
        "text_js_bits": js_bits(clean[0], candidate[0]),
        "reference_js_bits": js_bits(clean[1], candidate[1]),
        "key_group_js_bits": js_bits(clean[2], candidate[2]),
        "clean_mass": dict(zip(names, clean[2].mean(dim=(0, 1)).tolist())),
        "candidate_mass": dict(zip(names, candidate[2].mean(dim=(0, 1)).tolist())),
    }


def probe(pipe, image, prompt, settings, seed, blocks, queries):
    from diffusers.models.transformers import transformer_flux2 as flux

    if image.size != (settings["size"],) * 2:
        raise ValueError("Saved input size must match evaluation settings")
    image_tokens = (settings["size"] // (2 * pipe.vae_scale_factor)) ** 2
    records = {}
    active = None
    original = flux.dispatch_attention_fn

    def enter(index):
        def hook(_module, _args):
            nonlocal active
            active = index

        return hook

    def leave(_module, _args, _output):
        nonlocal active
        active = None

    def observe(query, key, value, *args, **kwargs):
        if active is not None and active not in records:
            if args or kwargs.get("attn_mask") is not None:
                raise ValueError("Probe expects unmasked joint attention")
            records[active] = sampled_attention(query, key, image_tokens, queries)
        return original(query, key, value, *args, **kwargs)

    def stop_after_first_step(pipeline, _step, _timestep, callback_kwargs):
        pipeline._interrupt = True
        return callback_kwargs

    with ExitStack() as stack:
        for index in blocks:
            attention = pipe.transformer.transformer_blocks[index].attn
            stack.callback(attention.register_forward_pre_hook(enter(index)).remove)
            stack.callback(attention.register_forward_hook(leave).remove)
        stack.enter_context(patch.object(flux, "dispatch_attention_fn", observe))
        # The conditional pass precedes the unconditional pass, so the first
        # observation per block is conditional. Keep the native 24-step schedule.
        result = pipe(
            image=image,
            prompt=prompt,
            width=image.width,
            height=image.height,
            num_inference_steps=settings["steps"],
            guidance_scale=settings["guidance"],
            generator=torch.Generator(device="cuda:0").manual_seed(seed),
            output_type="latent",
            callback_on_step_end=stop_after_first_step,
        ).images
    if set(records) != set(blocks):
        raise RuntimeError(
            f"Missing attention observations: {set(blocks) - set(records)}"
        )
    return records, result


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-5k", type=Path, required=True)
    parser.add_argument("--eval-10k", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[5, 17])
    parser.add_argument("--blocks", type=int, nargs="+", default=[0, 2, 4])
    parser.add_argument("--queries", type=int, default=64)
    args = parser.parse_args()
    from diffusers import Flux2KleinPipeline

    cases = args.cases or [
        p.parent.name for p in sorted(args.eval_10k.glob("test_*/settings.json"))
    ]
    if not cases or args.output.exists():
        parser.error("Need at least one case and a new output file")
    if min(args.blocks) < 0 or len(set(args.blocks)) != len(args.blocks):
        parser.error("Blocks must be distinct nonnegative indices")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings_list = []
    for case in cases:
        old, new = args.eval_5k / case, args.eval_10k / case
        for name in ("settings.json", "input_clean.png", "input_initial.png"):
            if (old / name).read_bytes() != (new / name).read_bytes():
                raise ValueError(f"Unmatched controls: {case}/{name}")
        settings_list.append(json.loads((new / "settings.json").read_text()))
    model = tuple(settings_list[0][k] for k in ("model", "revision"))
    if any(tuple(s[k] for k in ("model", "revision")) != model for s in settings_list):
        raise ValueError("All cases must use the same pinned editor")
    pipe = Flux2KleinPipeline.from_pretrained(
        model[0], revision=model[1], dtype=torch.bfloat16
    ).to("cuda:0")
    pipe.set_progress_bar_config(disable=True)
    checked = False
    with torch.inference_mode(), args.output.open("x") as file:
        for case, settings in zip(cases, settings_list):
            new, old = args.eval_10k / case, args.eval_5k / case
            inputs = {
                name: read_rgb(directory / f"input_{label}.png")
                for name, directory, label in (
                    ("clean", new, "clean"),
                    ("initial", new, "initial"),
                    ("5k", old, "trained"),
                    ("10k", new, "trained"),
                )
            }
            prompt = settings["prompts"]["manifest"]
            for seed in args.seeds:
                clean, first_latent = probe(
                    pipe,
                    inputs["clean"],
                    prompt,
                    settings,
                    seed,
                    args.blocks,
                    args.queries,
                )
                if not checked:
                    _, control_latent = probe(
                        pipe, inputs["clean"], prompt, settings, seed, [], args.queries
                    )
                    torch.testing.assert_close(
                        first_latent, control_latent, rtol=0, atol=0
                    )
                    checked = True
                    print(
                        "First-step latent exactly matches uninstrumented control",
                        flush=True,
                    )
                for name in ("initial", "5k", "10k"):
                    candidate, _ = probe(
                        pipe,
                        inputs[name],
                        prompt,
                        settings,
                        seed,
                        args.blocks,
                        args.queries,
                    )
                    for index in args.blocks:
                        row = {
                            "case": case,
                            "seed": seed,
                            "condition": name,
                            "block": index,
                            "queries": args.queries,
                            **compare(clean[index], candidate[index]),
                        }
                        print(json.dumps(row, allow_nan=False), file=file, flush=True)
                print(f"{case} seed {seed} complete", flush=True)


if __name__ == "__main__":
    main()
