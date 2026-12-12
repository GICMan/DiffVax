import math
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from diffvax.mask_free_attention import (
    observe_transformer,
    routing_loss,
    routing_statistics,
)


class RoutingLossTests(unittest.TestCase):
    def test_routing_statistics_match_dense_probabilities(self):
        rng = torch.Generator().manual_seed(2)
        query, key = (torch.randn(2, 11, 2, 3, generator=rng) for _ in range(2))
        ids = torch.tensor([0, 3])
        mass_logit, flat_kl = routing_statistics(query, key, 4, ids)
        logits = torch.einsum("bqhd,bkhd->bhqk", query[:, 3 + ids], key) / math.sqrt(3)
        expected_mass = logits.softmax(-1)[..., -4:].sum(dim=-1)
        expected_kl = -math.log(4) - logits[..., -4:].log_softmax(-1).mean(-1)
        torch.testing.assert_close(mass_logit.sigmoid(), expected_mass)
        torch.testing.assert_close(flat_kl, expected_kl)

    def test_uniform_term_is_optional_and_targets_are_detached(self):
        clean_logits = torch.zeros(1, 1, 1, requires_grad=True)
        protected_logits = torch.zeros_like(clean_logits, requires_grad=True)
        flat_kl = torch.ones_like(clean_logits, requires_grad=True)
        for uniform_weight in (0, 1):
            loss, stats = routing_loss(
                [(clean_logits, flat_kl)],
                [(protected_logits, flat_kl)],
                0.5,
                uniform_weight,
            )
            mass_grad, flat_grad, clean_grad = torch.autograd.grad(
                loss,
                (protected_logits, flat_kl, clean_logits),
                allow_unused=True,
            )
            torch.testing.assert_close(mass_grad, torch.full_like(mass_grad, -0.25))
            torch.testing.assert_close(
                flat_grad, torch.full_like(flat_grad, 0.75 * uniform_weight)
            )
            self.assertIsNone(clean_grad)
            self.assertEqual(stats["attention_target_mass"].item(), 0.75)

    def test_checkpointed_probe_preserves_output_and_has_gradient(self):
        from diffusers.models.transformers import transformer_flux2 as flux

        class Block(nn.Module):
            def forward(self, states):
                return flux.dispatch_attention_fn(states.sin(), states, states)

        class Transformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer_blocks = nn.ModuleList([Block()])
                self.gradient_checkpointing = True
                self._gradient_checkpointing_func = lambda block, *inputs: checkpoint(
                    block, *inputs, use_reentrant=False
                )

            def forward(self, states):
                if torch.is_grad_enabled():
                    return self._gradient_checkpointing_func(
                        self.transformer_blocks[0], states
                    )
                return self.transformer_blocks[0](states)

        def dispatch(q, k, v):
            return v + q + k

        model = Transformer()
        x = torch.randn(1, 11, 2, 4, generator=torch.Generator().manual_seed(2))
        x.requires_grad_()
        with patch.object(flux, "dispatch_attention_fn", dispatch):
            args = (model, (("dual", 0),), 4, torch.tensor([0, 3]))
            baseline = model(x)
            with torch.no_grad():
                clean_output, clean = observe_transformer(*args, lambda: model(x))
            observed, protected = observe_transformer(*args, lambda: model(x))
            torch.testing.assert_close(observed, baseline, rtol=0, atol=0)
            torch.testing.assert_close(clean_output, baseline, rtol=0, atol=0)
            loss, _ = routing_loss(clean, protected, 0.5, 1)
            (grad,) = torch.autograd.grad(loss, x, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0)
            (observed.mean() + loss).backward()
            self.assertTrue(torch.isfinite(x.grad).all())
