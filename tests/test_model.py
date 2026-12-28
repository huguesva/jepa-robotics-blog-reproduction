"""Fast CPU checks of the recipes and the evaluation metric (python -m unittest discover -s tests)."""
import unittest
from pathlib import Path

import numpy as np
import torch

from jepa_robotics.attention import contrast
from jepa_robotics.config import load_config
from jepa_robotics.model import WorldModel

ROOT = Path(__file__).resolve().parents[1]
KITCHEN = ["jepa", "vae", "jepa_reconstruction", "jepa_inverse", "jepa_masking", "jepa_masking_inverse"]


def small(recipe):
    """The recipe with a two-layer encoder so that the test runs in seconds."""
    cfg = load_config(ROOT / "configs" / f"{recipe}.json")
    m = WorldModel(cfg)
    m.encoder.blocks = m.encoder.blocks[:2]
    return m, cfg


class Recipes(unittest.TestCase):
    def test_configs_load(self):
        for f in sorted((ROOT / "configs").glob("*.json")):
            load_config(f)
        with self.assertRaises(KeyError):
            load_config({"not_a_key": 1})

    def test_losses_and_gradients(self):
        torch.manual_seed(0)
        x = torch.randn(2, 4, 3, 144, 256)
        act, ok = torch.randn(2, 3, 7), torch.ones(2, 3, dtype=torch.bool)
        expected = {"jepa": {"pred", "sigreg"}, "vae": {"rec_current", "kl"},
                    "jepa_reconstruction": {"rec_future", "rec_current"}, "jepa_inverse": {"inv"},
                    "jepa_masking": {"pred"}, "jepa_masking_inverse": {"inv"}}
        for recipe in KITCHEN:
            with self.subTest(recipe=recipe):
                m, _ = small(recipe)
                m.train()
                out, enc = m.loss(x, act, ok)
                self.assertTrue(expected[recipe] <= set(out), sorted(out))
                self.assertTrue(torch.isfinite(out["loss"]))
                out["loss"].backward()
                g = [p.grad for p in m.encoder.parameters() if p.requires_grad]
                self.assertTrue(all(t is not None and torch.isfinite(t).all() for t in g))
                self.assertEqual(tuple(enc["z"].shape), (2, 4, 192))

    def test_attention_rows(self):
        m, _ = small("jepa")
        a = m.eval().encoder(torch.randn(3, 3, 144, 256), return_attn=True)["cls_attn"]
        self.assertEqual(tuple(a.shape), (3, 2, 3, 144))  # (frames, layers, heads, patches)
        self.assertTrue(bool((a.sum(-1) <= 1 + 1e-5).all()))


class Metric(unittest.TestCase):
    def test_contrast(self):
        n, N = 5, 144
        cov = np.zeros((n, 2, N), np.float32)
        cov[:, 0, :16], cov[:, 1, 16:] = 1, 1  # first image row moving, the rest static
        attn = np.ones((n, 12, 3, N), np.float32)
        self.assertAlmostEqual(contrast(attn, cov), 0.0, places=5)  # uniform attention
        attn[..., :16] *= 4  # four times denser on moving patches
        self.assertAlmostEqual(contrast(attn, cov), 2.0, places=5)


if __name__ == "__main__":
    unittest.main()
