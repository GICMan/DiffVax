#!/usr/bin/env python3
"""Trace FLUX routing and intervene on within-reference attention at inference."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from probe_mask_free_attention import compare, js_bits, read_rgb, sampled_attention

TRACE_STEPS = (0, 3, 7, 11, 17, 23)
TRACE_BLOCKS = (0, 2, 4)


def flash(q, k, v):
    """Return Flash SDPA output and its FP32 log normalizer (BHLD layout)."""
    return torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)[:2]


def reference_delta(
    query, key, value, n, *, donor=None, permutation=None, uniform=False, shift=0.0
):
    """Replace within-reference routing and optionally shift its total mass."""
    q = query[:, -2 * n : -n].transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)
    ref_k, ref_v = k[:, :, -n:], v[:, :, -n:]
    _, full_lse = flash(q, k, v)
    before, ref_lse = flash(q, ref_k, ref_v)
    if donor is not None:
        donor_q, donor_k = (tensor.to(query.device) for tensor in donor)
        after, _ = flash(donor_q, donor_k, ref_v)
    elif permutation is not None:
        after, _ = flash(q, ref_k, ref_v.index_select(2, permutation))
    elif uniform:
        after = ref_v.float().mean(dim=2, keepdim=True)
    else:
        after = before
    mass = (ref_lse - full_lse).exp().unsqueeze(-1)
    delta = mass * (after.float() - before)
    if shift:
        nonref, _ = flash(q, k[:, :, :-n], v[:, :, :-n])
        mass_change = shift * ((1 - mass) if shift > 0 else mass)
        delta += mass_change * (after.float() - nonref)
    return delta.transpose(1, 2)


def observe_render(
    pipe,
    image,
    settings,
    seed,
    *,
    trace=False,
    capture=False,
    donor=None,
    shuffle=False,
    uniform=False,
    shift=0.0,
    patch_start=0,
    patch_end=24,
    dual_blocks=None,
    single_blocks=(),
    branches=(0, 1),
):
    from diffusers.models.transformers import transformer_flux2 as flux

    if settings["steps"] != 24 or image.size != (settings["size"],) * 2:
        raise ValueError("Expected a saved square input and the 24-step protocol")
    n = (image.width // (2 * pipe.vae_scale_factor)) ** 2
    dual = pipe.transformer.transformer_blocks
    dual_indices = range(len(dual)) if dual_blocks is None else dual_blocks
    selected = [(i, dual[i]) for i in dual_indices] + [
        (len(dual) + i, pipe.transformer.single_transformer_blocks[i])
        for i in single_blocks
    ]
    trace_blocks = tuple(i for i in TRACE_BLOCKS if i in dual_indices) + tuple(
        len(dual) + i for i in single_blocks
    )
    device = pipe._execution_device
    permutation = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(
        device
    )
    snapshots, saved = {}, {}
    calls = -1
    active = None
    applied = 0
    intervene = donor is not None or shuffle or uniform or shift != 0
    original = flux.dispatch_attention_fn

    def advance(_module, _args):
        nonlocal calls
        calls += 1

    def enter(index):
        def hook(_module, _args):
            nonlocal active
            active = index

        return hook

    def leave(_module, _args, _out):
        nonlocal active
        active = None

    def observe(query, key, value, *args, **kwargs):
        nonlocal applied
        if active is None:
            return original(query, key, value, *args, **kwargs)
        step, branch = divmod(calls, 2)
        in_window = patch_start <= step < patch_end and branch in branches
        patching = in_window and intervene
        tracing = trace and active in trace_blocks and step in TRACE_STEPS
        capturing = capture and in_window
        if tracing or capturing or patching:
            if args or kwargs.get("attn_mask") is not None:
                raise ValueError("Expected unmasked attention")
            if (
                query.shape != key.shape
                or query.shape[0] != 1
                or query.shape[1] <= 2 * n
            ):
                raise ValueError("Unexpected joint-attention layout")
        tag = (step, branch, active)
        if tracing:
            snapshots[tag] = tuple(
                t.cpu() for t in sampled_attention(query, key, n, 64)
            )
        if capturing:
            saved[tag] = (
                query[:, -2 * n : -n].transpose(1, 2).contiguous().cpu(),
                key[:, -n:].transpose(1, 2).contiguous().cpu(),
            )
        output = original(query, key, value, *args, **kwargs)
        if patching:
            delta = reference_delta(
                query,
                key,
                value,
                n,
                donor=donor[tag] if donor is not None else None,
                permutation=permutation if shuffle else None,
                uniform=uniform,
                shift=shift,
            )
            output = output.clone()
            current = output[:, -2 * n : -n]
            current.copy_((current.float() + delta).to(output.dtype))
            applied += 1
        return output

    with ExitStack() as stack:
        stack.callback(pipe.transformer.register_forward_pre_hook(advance).remove)
        for index, block in selected:
            stack.callback(block.attn.register_forward_pre_hook(enter(index)).remove)
            stack.callback(block.attn.register_forward_hook(leave).remove)
        stack.enter_context(patch.object(flux, "dispatch_attention_fn", observe))
        image = pipe(
            image=image,
            prompt=settings["prompts"]["manifest"],
            width=image.width,
            height=image.height,
            num_inference_steps=settings["steps"],
            guidance_scale=settings["guidance"],
            generator=torch.Generator(device=device).manual_seed(seed),
        ).images[0]
    expected = (patch_end - patch_start) * len(branches) * len(selected)
    if calls + 1 != 48 or (capture and len(saved) != expected):
        raise RuntimeError("Unexpected CFG calls or missing captured reference routing")
    if intervene and applied != expected:
        raise RuntimeError(f"Expected {expected} interventions, applied {applied}")
    if trace and len(snapshots) != 2 * len(trace_blocks) * len(TRACE_STEPS):
        raise RuntimeError("Missing trace observations")
    return image, snapshots, saved


def trace_row(clean, candidate):
    row = compare(clean, candidate)
    ref_a, ref_b = clean[1], candidate[1]
    row["head_reference_js_bits"] = [js_bits(a, b) for a, b in zip(ref_a, ref_b)]
    row["query_reference_js_bits"] = [
        js_bits(a, b) for a, b in zip(ref_a.transpose(0, 1), ref_b.transpose(0, 1))
    ]
    row["candidate_peak_reference_prob"] = float(ref_b.amax(dim=-1).mean())
    row["clean_peak_reference_prob"] = float(ref_a.amax(dim=-1).mean())
    row["mean_reference_map"] = ref_b.mean(dim=(0, 1)).tolist()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-5k", required=True, type=Path)
    parser.add_argument("--eval-10k", required=True, type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[5, 17])
    parser.add_argument("--patch-start", type=int, default=0)
    parser.add_argument("--patch-end", type=int, default=24)
    parser.add_argument("--dual-blocks", nargs="+", type=int)
    parser.add_argument("--single-blocks", nargs="+", type=int, default=[])
    parser.add_argument("--boost-fraction", type=float, default=0.5)
    parser.add_argument(
        "--branches", nargs="+", type=int, choices=[0, 1], default=[0, 1]
    )
    parser.add_argument("--no-5k", action="store_true", help="Skip the 5k trace")
    parser.add_argument(
        "--no-trace", action="store_true", help="Save only interventions"
    )
    parser.add_argument(
        "--interventions",
        nargs="+",
        default=["restore", "transplant", "shuffle"],
        choices=[
            "restore",
            "transplant",
            "shuffle",
            "boost",
            "boosted_shuffle",
            "uniform",
            "boosted_uniform",
            "starve",
        ],
    )
    parser.add_argument("--sham", action="store_true", help="Verify self-donation once")
    args = parser.parse_args()
    if not 0 <= args.patch_start < args.patch_end <= 24:
        parser.error("Require 0 <= patch-start < patch-end <= 24")
    for blocks in (args.dual_blocks or [], args.single_blocks):
        if len(set(blocks)) != len(blocks) or any(i < 0 for i in blocks):
            parser.error(
                "Block indices must be distinct and nonnegative in each stream"
            )
    if not 0 < args.boost_fraction <= 1:
        parser.error("--boost-fraction must be in (0, 1]")
    if len(set(args.branches)) != len(args.branches):
        parser.error("Branch indices must be distinct (0 conditional, 1 unconditional)")

    from diffusers import Flux2KleinPipeline

    old, new = args.eval_5k / args.case, args.eval_10k / args.case
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("settings.json", "input_clean.png"):
        if (old / name).read_bytes() != (new / name).read_bytes():
            raise ValueError(f"Unmatched {name}")
    settings = json.loads((new / "settings.json").read_text())
    (args.output / "protocol.json").write_text(
        json.dumps({"settings": settings, **vars(args)}, default=str, indent=2) + "\n"
    )
    pipe = Flux2KleinPipeline.from_pretrained(
        settings["model"], revision=settings["revision"], dtype=torch.bfloat16
    ).to("cuda:0")
    pipe.set_progress_bar_config(disable=True)
    clean_input, protected_input = (
        read_rgb(new / f"input_{s}.png") for s in ("clean", "trained")
    )
    old_input = read_rgb(old / "input_trained.png")

    def render(image, seed, **kwargs):
        return observe_render(
            pipe,
            image,
            settings,
            seed,
            patch_start=args.patch_start,
            patch_end=args.patch_end,
            dual_blocks=args.dual_blocks,
            single_blocks=args.single_blocks,
            branches=args.branches,
            **kwargs,
        )

    with torch.inference_mode(), (args.output / "trace.jsonl").open("w") as file:
        for seed in args.seeds:
            tracing = not args.no_trace
            need_protected = tracing or "transplant" in args.interventions
            clean_img, clean_trace, clean_bank = render(
                clean_input,
                seed,
                trace=tracing,
                capture=args.sham or "restore" in args.interventions,
            )
            baselines = [(clean_img, new, "clean")]
            prot_trace, prot_bank = {}, None
            if need_protected:
                prot_img, prot_trace, prot_bank = render(
                    protected_input,
                    seed,
                    trace=tracing,
                    capture="transplant" in args.interventions,
                )
                baselines.append((prot_img, new, "trained"))
            for baseline, directory, suffix in baselines:
                expected = read_rgb(directory / f"manifest_{seed}_{suffix}.png")
                if baseline.tobytes() != expected.tobytes():
                    raise RuntimeError(
                        f"Tracing changed or failed to reproduce seed {seed} {suffix}"
                    )
            traces = {"clean": clean_trace, "10k": prot_trace}
            if tracing and not args.no_5k:
                old_img, traces["5k"], _ = render(old_input, seed, trace=True)
                if (
                    old_img.tobytes()
                    != read_rgb(old / f"manifest_{seed}_trained.png").tobytes()
                ):
                    raise RuntimeError(f"Tracing failed to reproduce 5k seed {seed}")
            for condition, observations in traces.items():
                for (step, branch, block), observation in observations.items():
                    row = {
                        "case": args.case,
                        "seed": seed,
                        "step": step,
                        "branch": branch,
                        "block": block,
                        "condition": condition,
                        **trace_row(clean_trace[step, branch, block], observation),
                    }
                    print(json.dumps(row, allow_nan=False), file=file)
            file.flush()
            print(f"seed {seed}: baseline traces match saved renders", flush=True)
            if args.sham and seed == args.seeds[0]:
                sham, _, _ = render(clean_input, seed, donor=clean_bank)
                if sham.tobytes() != clean_img.tobytes():
                    raise RuntimeError("Self-donation changed the baseline")
                print("self-donation exactly matches the clean baseline", flush=True)
            treatments = {
                "restore": (protected_input, {"donor": clean_bank}),
                "transplant": (clean_input, {"donor": prot_bank}),
                "shuffle": (clean_input, {"shuffle": True}),
                "boost": (clean_input, {"shift": args.boost_fraction}),
                "boosted_shuffle": (
                    clean_input,
                    {"shift": args.boost_fraction, "shuffle": True},
                ),
                "uniform": (clean_input, {"uniform": True}),
                "boosted_uniform": (
                    clean_input,
                    {"shift": args.boost_fraction, "uniform": True},
                ),
                "starve": (clean_input, {"shift": -0.75}),
            }
            for name in args.interventions:
                recipient, kwargs = treatments[name]
                edited, _, _ = render(recipient, seed, **kwargs)
                edited.save(args.output / f"{seed}_{name}.png")
                print(f"seed {seed}: {name} complete", flush=True)
            del clean_bank, prot_bank


if __name__ == "__main__":
    main()
