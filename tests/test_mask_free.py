import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from diffvax.mask_free import (
    FluxRollout,
    MaskFreeDiffVax,
    enable_flux_checkpointing,
    latent_alignment,
    latent_cosine_objective,
    latent_rms_distance,
    latent_subspace_alignment,
    latent_subspace_energy,
    orthogonal_rollout_objective,
)
from scripts.train_mask_free import (
    epoch_record,
    load_cases,
    parse_args,
    sample_neighbor_rows,
    shard_rows,
)


class FakeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.dtype = torch.float32
        self.config = SimpleNamespace(in_channels=12)
        self.scale = nn.Parameter(torch.tensor(0.5), requires_grad=False)
        self.times = []

    def forward(self, hidden_states, timestep, encoder_hidden_states, **kwargs):
        self.times.append(timestep[0].item())
        if timestep.shape != (hidden_states.shape[0],):
            raise ValueError("Expected one timestep per item")
        return (
            hidden_states.mean(dim=1, keepdim=True).expand_as(hidden_states)
            * self.scale
            + encoder_hidden_states,
        )


class FakePipe:
    def __init__(self):
        self.transformer = FakeTransformer()
        self.vae = SimpleNamespace(dtype=torch.float32)

    def encode_prompt(self, prompt, **kwargs):
        prompts = [prompt] if isinstance(prompt, str) else prompt
        embeds = torch.tensor([float(text) for text in prompts]).view(-1, 1, 1)
        return embeds, torch.zeros(len(prompts), 1, 4)

    def prepare_latents(self, batch_size, **kwargs):
        return torch.ones(batch_size, 2, 3), torch.zeros(batch_size, 2, 4)

    def _encode_vae_image(self, rgb, generator):
        return rgb

    def _pack_latents(self, latent):
        return latent.flatten(2).transpose(1, 2)

    def _prepare_image_ids(self, images):
        if len(images) != 1 or images[0].shape[0] != 1:
            raise ValueError("Expected only one reference grid")
        return torch.ones(1, 2, 4)


class MaskFreeTests(unittest.TestCase):
    def test_ddp_shards_are_disjoint_and_drop_incomplete_batch(self):
        rows = list(range(19))
        shards = [shard_rows(rows, rank, 8) for rank in range(8)]
        self.assertTrue(all(len(shard) == 2 for shard in shards))
        self.assertEqual([row for batch in zip(*shards) for row in batch], rows[:16])
        self.assertEqual(shard_rows(rows, 0, 1), rows)
        with self.assertRaisesRegex(ValueError, "Need at least 8 training rows"):
            shard_rows(rows[:7], 0, 8)

    def test_ddp_pads_to_cover_all_500_rows(self):
        rows = list(range(500))
        shards = [shard_rows(rows, rank, 8, pad=True) for rank in range(8)]
        self.assertTrue(all(len(shard) == 63 for shard in shards))
        self.assertEqual(
            [row for batch in zip(*shards) for row in batch], rows + rows[:4]
        )
        self.assertEqual(len(shard_rows(rows[:496], 0, 8, pad=True)), 62)

    def test_ddp_drops_rows_incomplete_at_larger_global_batch(self):
        rows = list(range(23))
        shards = [shard_rows(rows, rank, 4, batch_size=2) for rank in range(4)]
        self.assertTrue(all(len(shard) == 4 for shard in shards))
        self.assertEqual([row for batch in zip(*shards) for row in batch], rows[:16])
        with self.assertRaisesRegex(ValueError, "Need at least 8 training rows"):
            shard_rows(rows[:7], 0, 4, batch_size=2)

    def test_epoch_means_and_partial_pass_are_distinct(self):
        totals = {"loss": 12.0, "edit_loss": 8.0, "fidelity_mae": 0.8}
        full = epoch_record(totals, step=4, steps_per_epoch=4, global_batch_size=16)
        self.assertEqual((full["epoch"], full["updates"], full["examples"]), (1, 4, 64))
        self.assertTrue(full["complete"])
        self.assertEqual(full["examples_seen"], 64)
        self.assertEqual(
            (full["loss"], full["edit_loss"], full["fidelity_mae"]), (3, 2, 0.2)
        )
        partial = epoch_record(totals, step=6, steps_per_epoch=4, global_batch_size=16)
        self.assertEqual(
            (partial["epoch"], partial["updates"], partial["examples"]), (2, 2, 32)
        )
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["examples_seen"], 96)
        self.assertEqual(partial["loss"], 6.0)

    def test_paired_clean_edit_uses_the_same_noise_without_advancing_rng(self):
        cpu = torch.device("cpu")
        pipe = FakePipe()
        pipe.prepare_latents = lambda batch_size, generator, **kwargs: (
            torch.randn(batch_size, 2, 3, generator=generator),
            torch.zeros(batch_size, 2, 4),
        )
        editor = FluxRollout(pipe, cpu, cpu, steps=4)
        image = torch.full((1, 3, 1, 2), 0.4, requires_grad=True)
        text = editor.encode_prompt(["1.0"])
        generator = torch.Generator().manual_seed(17)
        before = generator.get_state()
        target = editor.paired_clean_edit_target(image, text, generator)
        self.assertFalse(target.requires_grad)
        self.assertTrue(torch.equal(generator.get_state(), before))
        output, _ = editor.predict(image, text, generator)
        torch.testing.assert_close(output, target)
        self.assertTrue(output.requires_grad)
        self.assertFalse(torch.equal(generator.get_state(), before))

    def test_wandb_resume_requires_weight_checkpoint_and_epoch_offset(self):
        base = ["--output-dir", "unused", "--wandb-resume-id", "existing"]
        for args in (base, [*base, "--wandb", "--epoch-offset", "3"]):
            with self.assertRaises(SystemExit):
                parse_args(args)
        parsed = parse_args(
            [
                *base,
                "--wandb",
                "--epoch-offset",
                "3",
                "--init-checkpoint",
                "weights.pth",
            ]
        )
        self.assertEqual(parsed.wandb_resume_id, "existing")
        self.assertEqual(parsed.epoch_offset, 3)

    def test_attention_only_requires_a_positive_weight(self):
        args = ["--output-dir", "unused", "--edit-objective", "attention-only"]
        with self.assertRaises(SystemExit):
            parse_args(args)
        parsed = parse_args([*args, "--attention-weight", "1.7"])
        self.assertEqual(parsed.edit_objective, "attention-only")
        self.assertIsNone(parsed.init_checkpoint)

    def test_orthogonal_objective_allows_disabling_norm_loss(self):
        base = ["--output-dir", "unused", "--edit-objective", "orthogonal-latent"]
        self.assertEqual(parse_args(base).latent_norm_weight, 1.0)
        self.assertEqual(
            parse_args([*base, "--latent-norm-weight", "0"]).latent_norm_weight, 0
        )
        for value in ("-1", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                parse_args([*base, "--latent-norm-weight", value])

    def test_subspace_energy_is_centered_normalized_and_differentiable(self):
        mean = torch.tensor([2.0, -1.0], requires_grad=True)
        basis = torch.tensor([[1.0], [0.0]], requires_grad=True)
        prediction = torch.tensor([[[3.0, 0.0]], [[2.0, 4.0]]], requires_grad=True)
        energy, norm = latent_subspace_energy(prediction, mean, basis)
        torch.testing.assert_close(energy, torch.tensor([0.5, 0.0]))
        torch.testing.assert_close(norm, torch.tensor([2.0**0.5, 5.0]))
        energy.sum().backward()
        torch.testing.assert_close(
            prediction.grad, torch.tensor([[[0.5, -0.5]], [[0.0, 0.0]]])
        )
        self.assertIsNone(mean.grad)
        self.assertIsNone(basis.grad)

    def test_subspace_cosine_centers_both_vectors_and_ignores_complement(self):
        mean = torch.tensor([2.0, -1.0, 10.0], requires_grad=True)
        basis = torch.eye(3)[:, :2].requires_grad_()
        clean = torch.tensor([[3.0, -1.0, -80.0]], requires_grad=True)
        prediction = torch.tensor([[3.0, 0.0, 120.0]], requires_grad=True)
        cosine, pred_norm, clean_norm = latent_subspace_alignment(
            prediction, clean, mean, basis
        )
        torch.testing.assert_close(pred_norm, torch.tensor([2.0**0.5]))
        torch.testing.assert_close(clean_norm, torch.tensor([1.0]))
        loss = cosine.square().mean()
        torch.testing.assert_close(loss, torch.tensor(0.5))
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([[0.5, -0.5, 0.0]]))
        for frozen in (clean, mean, basis):
            self.assertIsNone(frozen.grad)

    def test_subspace_requires_matched_four_step_rollout(self):
        for objective in ("subspace-latent", "subspace-orthogonal-latent"):
            base = ["--output-dir", "unused", "--edit-objective", objective]
            flags = ["--subspace-artifact", "bases.pt", "--subspace-basis", "pca"]
            for args in (base, [*base, *flags, "--denoise-steps", "5"]):
                with self.assertRaises(SystemExit):
                    parse_args(args)
            parsed = parse_args([*base, *flags, "--denoise-steps", "4"])
            self.assertEqual(parsed.subspace_basis, "pca")

    def test_orthogonal_every_step_is_opt_in(self):
        argv = ["--output-dir", "unused"]
        flag = "--orthogonal-every-step"
        self.assertFalse(parse_args(argv).orthogonal_every_step)
        with self.assertRaises(SystemExit):
            parse_args([*argv, flag])
        args = parse_args([*argv, "--edit-objective", "orthogonal-latent", flag])
        self.assertTrue(args.orthogonal_every_step)

    def test_neighbor_pairs_are_fixed_nonself_and_drawn_from_the_full_split(self):
        source = {"source_sha256": "a", "file_name": "a.png"}
        duplicate = {**source, "edit_prompt": "another prompt"}
        neighbor = {"source_sha256": "b", "file_name": "b.png"}
        with tempfile.TemporaryDirectory() as temporary:
            split = Path(temporary)
            manifest = split / "metadata.jsonl"
            manifest.write_text(json.dumps(source) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "two distinct train images"):
                sample_neighbor_rows(split, [source], seed=5)
            manifest.write_text(
                "\n".join(map(json.dumps, [source, duplicate, neighbor])),
                encoding="utf-8",
            )
            self.assertEqual(
                sample_neighbor_rows(split, [source, duplicate], seed=5),
                {"a": neighbor},
            )
            self.assertEqual(
                sample_neighbor_rows(split, [neighbor, duplicate], seed=5),
                {"a": neighbor, "b": source},
            )

    def test_partial_checkpointing_is_opt_in_and_keeps_input_gradients(self):
        first = nn.Linear(3, 3).requires_grad_(False)
        last = nn.Linear(3, 3).requires_grad_(False)
        transformer = SimpleNamespace(
            single_transformer_blocks=nn.ModuleList([first, last]),
            enable_gradient_checkpointing=Mock(),
        )
        argv = ["--output-dir", "unused"]
        self.assertEqual(parse_args(argv).uncheckpointed_flux_blocks, 0)
        args = parse_args([*argv, "--uncheckpointed-flux-blocks", "1"])
        self.assertEqual(args.uncheckpointed_flux_blocks, 1)
        with self.assertRaises(SystemExit):
            parse_args([*argv, "--uncheckpointed-flux-blocks", "-1"])
        enable_flux_checkpointing(transformer)
        transformer.enable_gradient_checkpointing.assert_called_once_with()
        with self.assertRaisesRegex(ValueError, "between 0 and 2"):
            enable_flux_checkpointing(transformer, 3)
        enable_flux_checkpointing(transformer, 1)
        (run_block,) = transformer.enable_gradient_checkpointing.call_args.args
        x = torch.ones(1, 3, requires_grad=True)
        with patch("diffvax.mask_free.checkpoint", wraps=checkpoint) as ckpt:
            result = run_block(last, run_block(first, x))
            ckpt.assert_called_once_with(first.__call__, x, use_reentrant=False)
        expected = last(first(x))
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(
            torch.autograd.grad(result.sum(), x)[0],
            torch.autograd.grad(expected.sum(), x)[0],
        )

    def test_invalid_training_limits_are_rejected(self):
        for flag, value in (
            ("--max-seconds", "nan"),
            ("--checkpoint-every-seconds", "0"),
            ("--batch-size", "0"),
        ):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                parse_args(["--output-dir", "unused", flag, value])

    def test_overfit_cases_use_train_prompts_and_fixed_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            split = root / "train"
            split.mkdir()
            rows = [
                {
                    "source_sha256": "a",
                    "file_name": "a.png",
                    "edit_prompt": "Add a cat",
                },
                {
                    "source_sha256": "b",
                    "file_name": "b.png",
                    "edit_prompt": "Add a dog",
                },
            ]
            (split / "metadata.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            definitions = [
                {"id": "b", "source_sha256": "b", "novel_prompt": "Remove the door"},
                {"id": "a", "source_sha256": "a", "novel_prompt": "Remove the window"},
            ]
            path = root / "cases.json"
            path.write_text(json.dumps(definitions), encoding="utf-8")
            actual_split, cases = load_cases(root, path)
            self.assertEqual(actual_split, split)
            self.assertEqual([row["id"] for row in cases], ["b", "a"])
            self.assertEqual(cases[0]["edit_prompt"], "Add a dog")
            self.assertEqual(cases[0]["novel_prompt"], "Remove the door")
            definitions[1]["source_sha256"] = "not-in-train"
            path.write_text(json.dumps(definitions), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "absent from train split"):
                load_cases(root, path)

    def test_held_out_cases_can_use_only_manifest_prompts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            split = root / "test"
            split.mkdir()
            row = {"source_sha256": "a", "edit_prompt": "Add a cat"}
            (split / "metadata.jsonl").write_text(json.dumps(row), encoding="utf-8")
            cases = root / "cases.json"
            cases.write_text(json.dumps([{"id": "a", "source_sha256": "a"}]))
            resolved, rows = load_cases(root, cases, "test", require_novel=False)
            self.assertEqual((resolved, rows), (split, [{**row, "id": "a"}]))

    def test_pixel_budget_under_bf16_autocast(self):
        model = MaskFreeDiffVax(epsilon_px=8)
        model.network = nn.Conv2d(3, 3, 1)
        with torch.no_grad():
            model.network.weight.zero_()
            model.network.bias.copy_(torch.tensor([10.0, -10.0, 10.0]))
        clean = torch.tensor([0.5, 0.5, 0.999]).view(1, 3, 1, 1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            protected = model(clean)
        self.assertEqual(protected.dtype, clean.dtype)
        self.assertLessEqual((protected - clean).abs().max().item(), 8 / 255 + 1e-7)
        self.assertEqual(protected.max().item(), 1.0)

    def test_conditioning_backpropagates_through_frozen_editor(self):
        pipe = FakePipe()
        editor = FluxRollout(pipe, torch.device("cpu"), torch.device("cpu"))
        protected = torch.full((1, 3, 1, 2), 0.25, requires_grad=True)
        prediction, condition = editor.predict(
            protected, editor.encode_prompt("0"), None
        )
        condition.retain_grad()
        self.assertEqual(prediction.shape, (1, 2, 3))
        prediction.square().mean().backward()
        self.assertGreater(condition.grad.norm().item(), 0)
        self.assertGreater(protected.grad.norm().item(), 0)
        self.assertIsNone(pipe.transformer.scale.grad)

    def test_batched_rollout_matches_individual_image_prompt_pairs(self):
        pipe = FakePipe()
        editor = FluxRollout(pipe, torch.device("cpu"), torch.device("cpu"), steps=4)
        images = torch.tensor([0.2, 0.6]).view(2, 1, 1, 1).expand(2, 3, 1, 2)
        images = images.clone().requires_grad_()
        prompts = ["0", "0.25"]
        pred, tokens = editor.predict(images, editor.encode_prompt(prompts), None)
        singles = [
            editor.predict(image, editor.encode_prompt(prompt), None)
            for image, prompt in zip(images.split(1), prompts)
        ]
        torch.testing.assert_close(pred, torch.cat([p for p, _ in singles]))
        torch.testing.assert_close(tokens, torch.cat([c for _, c in singles]))
        self.assertFalse(torch.equal(pred[0], pred[1]))
        (grad,) = torch.autograd.grad(pred[0].sum(), images, retain_graph=True)
        self.assertGreater(grad[0].norm().item(), 0)
        self.assertEqual(grad[1].norm().item(), 0)
        pred.square().mean().backward()
        self.assertTrue(torch.isfinite(images.grad).all())
        self.assertTrue((images.grad.flatten(1).norm(dim=1) > 0).all())
        with self.assertRaisesRegex(ValueError, "one prompt per source image"):
            editor.predict(images, editor.encode_prompt("0"), None)

    def test_latent_alignment_penalizes_parallel_and_collapsed_outputs(self):
        reference = torch.tensor([[[2.0, 0.0]]]).expand(5, -1, -1)
        predictions = torch.tensor(
            [[[0, 2]], [[0, 1]], [[0, 0]], [[2, 0]], [[-2, 0]]], dtype=torch.bfloat16
        )
        cosine, ratio = latent_alignment(predictions, reference)
        torch.testing.assert_close(cosine, torch.tensor([0.0, 0.0, 0.0, 1.0, -1.0]))
        torch.testing.assert_close(ratio, torch.tensor([1.0, 0.5, 0.0, 1.0, 1.0]))
        loss = cosine.square() + (ratio - 1).square()
        torch.testing.assert_close(loss, torch.tensor([0.0, 0.25, 1.0, 1.0, 1.0]))

    def test_orthogonal_loss_backpropagates_to_protected_rgb(self):
        pipe = FakePipe()
        editor = FluxRollout(pipe, torch.device("cpu"), torch.device("cpu"))
        clean = torch.tensor(
            [[[[1.0, 0.0]], [[0.5, 0.5]], [[0.5, 0.5]]]], requires_grad=True
        )
        protected = torch.full_like(clean, 0.25, requires_grad=True)
        target = editor.image_target(clean)
        torch.testing.assert_close(target, torch.tensor([[[1.0, 0, 0], [-1.0, 0, 0]]]))
        self.assertFalse(target.requires_grad)
        prediction, condition = editor.predict(
            protected, editor.encode_prompt("0"), None
        )
        condition.retain_grad()
        cosine, ratio = latent_alignment(prediction, target)
        (cosine.square() + (ratio - 1).square()).mean().backward()
        self.assertGreater(condition.grad.norm().item(), 0)
        self.assertGreater(protected.grad.norm().item(), 0)
        self.assertIsNone(clean.grad)
        self.assertIsNone(pipe.transformer.scale.grad)

    def test_orthogonal_rollout_averages_all_post_euler_losses(self):
        pipe = FakePipe()
        device = torch.device("cpu")
        editor = FluxRollout(pipe, device, device, steps=4)
        protected = torch.tensor([0.25, 0.5, 0.75]).view(1, 3, 1, 1).repeat(1, 1, 1, 2)
        protected.requires_grad_()
        target = torch.tensor([[[2.0, 0, 0], [0, 0, 0]]], requires_grad=True)
        states = []
        text = editor.encode_prompt("0")
        final, condition = editor.predict(protected, text, None, on_step=states.append)
        self.assertEqual(len(states), 4)
        self.assertIs(states[-1], final)
        self.assertEqual(pipe.transformer.times, [1.0, 0.75, 0.5, 0.25])
        expected = torch.ones_like(final)
        for state in states:
            expected = expected - (expected + condition) / 16
            torch.testing.assert_close(state, expected)

        loss, cosines, ratios, norm_loss = orthogonal_rollout_objective(
            states, target, 2
        )
        self.assertEqual(cosines.shape, (4, 1))
        torch.testing.assert_close(norm_loss, (ratios - 1).square().mean())
        torch.testing.assert_close(loss, cosines.square().mean() + 2 * norm_loss)
        terminal_loss = latent_cosine_objective(final, target, 2, align=False)[0]
        self.assertNotAlmostEqual(loss.item(), terminal_loss.item())
        single_loss = orthogonal_rollout_objective([final], target, 2)[0]
        torch.testing.assert_close(single_loss, terminal_loss)
        condition.retain_grad()
        loss.backward()
        for grad in (condition.grad, protected.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)
        self.assertIsNone(target.grad)
        self.assertIsNone(pipe.transformer.scale.grad)

    def test_neighbor_objective_uses_signed_cosine_and_optional_norm_penalty(self):
        target = torch.tensor([[1.0, 0.0]], requires_grad=True)
        for direction, expected in ((1, 0.0), (-1, 2.0)):
            prediction = torch.tensor([[2.0 * direction, 0.0]], dtype=torch.bfloat16)
            loss, cosine, ratio, norm_loss = latent_cosine_objective(
                prediction, target, 0.5, align=True
            )
            self.assertEqual(loss.dtype, torch.float32)
            self.assertAlmostEqual(loss.item(), expected + 0.5)
            self.assertEqual(cosine.item(), direction)
            self.assertEqual(ratio.item(), 2.0)
            self.assertEqual(norm_loss.item(), 1.0)

    def test_neighbor_alignment_backpropagates_through_frozen_editor(self):
        args = parse_args(
            [
                "--output-dir",
                "unused",
                "--edit-objective",
                "neighbor-latent",
                "--latent-norm-weight",
                "0",
            ]
        )
        pipe = FakePipe()
        editor = FluxRollout(pipe, torch.device("cpu"), torch.device("cpu"))
        protected = torch.full((1, 3, 1, 2), 0.25, requires_grad=True)
        neighbor = torch.tensor(
            [[[[1.0, 0.5]], [[0.5, 0.5]], [[0.5, 0.5]]]], requires_grad=True
        )
        target = editor.image_target(neighbor)
        text = editor.encode_prompt("0")
        prediction, condition = editor.predict(protected, text, None)
        condition.retain_grad()
        loss, cosine, _, _ = latent_cosine_objective(
            prediction, target, args.latent_norm_weight, align=True
        )
        loss.backward()
        self.assertGreater(condition.grad.norm().item(), 0)
        self.assertGreater(protected.grad.norm().item(), 0)
        self.assertIsNone(neighbor.grad)
        self.assertIsNone(pipe.transformer.scale.grad)
        with torch.no_grad():
            updated, _ = editor.predict(protected - 0.1 * protected.grad, text, None)
            next_cosine, _ = latent_alignment(updated, target)
            self.assertGreater(next_cosine.item(), cosine.item())

    def test_latent_distance_uses_fp32_euclidean_distance_per_image(self):
        reference = torch.zeros(2, 1, 2, requires_grad=True)
        prediction = torch.tensor(
            [[[3.0, 4.0]], [[0.0, 0.0]]], dtype=torch.bfloat16, requires_grad=True
        )
        distance = latent_rms_distance(prediction, reference)
        torch.testing.assert_close(distance, torch.tensor([5.0, 0.0]) / 2**0.5)
        (-distance.mean()).backward()
        self.assertIsNone(reference.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue((prediction.grad[0] < 0).all())
        self.assertTrue((prediction.grad[1] == 0).all())

    def test_maximizing_latent_distance_backpropagates_through_frozen_editor(self):
        args = parse_args(
            ["--output-dir", "unused", "--edit-objective", "latent-distance"]
        )
        self.assertEqual(args.edit_objective, "latent-distance")
        pipe = FakePipe()
        editor = FluxRollout(pipe, torch.device("cpu"), torch.device("cpu"))
        protected = torch.full((1, 3, 1, 2), 0.25, requires_grad=True)
        text = editor.encode_prompt("0")
        prediction, condition = editor.predict(protected, text, None)
        condition.retain_grad()
        reference = torch.zeros_like(prediction)
        distance = latent_rms_distance(prediction, reference).mean()
        (-distance).backward()
        self.assertGreater(condition.grad.norm().item(), 0)
        self.assertGreater(protected.grad.norm().item(), 0)
        self.assertIsNone(pipe.transformer.scale.grad)
        with torch.no_grad():
            updated, _ = editor.predict(protected - 0.1 * protected.grad, text, None)
            self.assertGreater(
                latent_rms_distance(updated, reference).item(), distance.item()
            )

    def test_decoded_gray_loss_backpropagates_to_protected_rgb(self):
        pipe = FakePipe()
        pipe.vae_scale_factor = 1
        pipe.vae.config = SimpleNamespace(batch_norm_eps=0.0)
        pipe.vae.bn = SimpleNamespace(
            running_mean=torch.ones(3), running_var=torch.full((3,), 4.0)
        )
        pipe._unpack_latents_with_ids = lambda x, ids, h, w: x.transpose(1, 2)[
            ..., None
        ]
        pipe._unpatchify_latents = lambda x: x
        pipe.vae.decode = lambda x, return_dict: (0.1 * x,)
        editor = FluxRollout(pipe, torch.device("cpu"), torch.device("cpu"))
        protected = torch.full((1, 3, 1, 2), 0.25, requires_grad=True)
        text = editor.encode_prompt("0")
        latents, _ = editor.predict(protected, text, None)
        rgb, condition = editor.predict(protected, text, None, decode_rgb=True)
        torch.testing.assert_close(
            rgb, 0.1 * (2 * latents.transpose(1, 2)[..., None] + 1)
        )
        condition.retain_grad()
        rgb.abs().mean().backward()
        self.assertGreater(condition.grad.norm().item(), 0)
        self.assertGreater(protected.grad.norm().item(), 0)
        self.assertIsNone(pipe.transformer.scale.grad)

    def test_four_step_schedule_and_terminal_flow(self):
        pipe = FakePipe()
        editor = FluxRollout(pipe, torch.device("cpu"), torch.device("cpu"), steps=4)
        sigmas = editor.sigmas.tolist()
        self.assertEqual(sigmas, [1.0, 0.75, 0.5, 0.25, 0.0])
        protected = torch.full((1, 3, 1, 2), 0.25, requires_grad=True)
        prediction, condition = editor.predict(
            protected, editor.encode_prompt("0"), None
        )
        self.assertEqual(pipe.transformer.times, sigmas[:-1])
        expected = 1.0
        for current, following in zip(sigmas, sigmas[1:]):
            expected += (following - current) * 0.25 * (expected - 0.5)
        torch.testing.assert_close(prediction, torch.full_like(prediction, expected))
        condition.retain_grad()
        prediction.square().mean().backward()
        self.assertGreater(condition.grad.norm().item(), 0)
        self.assertGreater(protected.grad.norm().item(), 0)
        self.assertIsNone(pipe.transformer.scale.grad)


if __name__ == "__main__":
    unittest.main()
