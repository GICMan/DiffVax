import unittest

import torch

from scripts.animate_flux_latents import latent_walk


class LatentWalkTest(unittest.TestCase):
    def test_closed_walk_visits_each_anchor_once(self):
        anchors = torch.tensor([0.0, 2.0, 6.0])
        frames = torch.stack(list(latent_walk(anchors, frames_per_segment=4)))

        self.assertEqual(len(frames), 12)
        torch.testing.assert_close(frames[::4], anchors)
        torch.testing.assert_close(frames[2::4], torch.tensor([1.0, 4.0, 3.0]))
        self.assertGreater(frames[-1], 0)
        self.assertLess(frames[-1], 3)

    def test_two_anchors_make_a_round_trip(self):
        anchors = torch.tensor([[0.0, 2.0], [2.0, 0.0]])
        frames = torch.stack(list(latent_walk(anchors, frames_per_segment=2)))

        torch.testing.assert_close(
            frames, torch.tensor([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0], [1.0, 1.0]])
        )
