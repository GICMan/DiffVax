import unittest

import torch

from scripts.probe_mask_free_attention import compare, js_bits, sampled_attention


class AttentionProbeTests(unittest.TestCase):
    def test_uniform_qk_partitions_text_generated_and_reference(self):
        qk = torch.zeros(1, 11, 2, 8)
        text, reference, mass = sampled_attention(qk, qk, image_tokens=4, queries=3)
        torch.testing.assert_close(text, torch.full((2, 3, 3), 1 / 3))
        torch.testing.assert_close(reference, torch.full((2, 3, 4), 1 / 4))
        torch.testing.assert_close(
            mass, torch.tensor([3 / 11, 4 / 11, 4 / 11]).expand(2, 3, 3)
        )

    def test_reference_mass_can_change_without_changing_reference_routing(self):
        query = torch.ones(1, 11, 2, 8)
        key = torch.zeros_like(query)
        clean = sampled_attention(query, key, image_tokens=4, queries=3)
        key[:, -4:] = 1
        candidate = sampled_attention(query, key, image_tokens=4, queries=3)
        stats = compare(clean, candidate)
        self.assertEqual(stats["reference_js_bits"], 0)
        self.assertGreater(stats["key_group_js_bits"], 0)
        self.assertGreater(
            stats["candidate_mass"]["reference"], stats["clean_mass"]["reference"]
        )

    def test_disjoint_distributions_have_one_bit_of_divergence(self):
        self.assertEqual(js_bits(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])), 1)
