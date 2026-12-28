import math
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sd"))

from attention import SelfAttention
from ddpm import DDPMSampler
import pipeline


class AttentionTests(unittest.TestCase):
    def test_causal_attention_matches_reference(self):
        torch.manual_seed(1)
        layer = SelfAttention(2, 8)
        x = torch.randn(2, 5, 8)
        q, k, v = [
            t.reshape(2, 5, 2, 4).transpose(1, 2)
            for t in (layer.q_proj(x), layer.k_proj(x), layer.v_proj(x))
        ]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(4)
        mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
        weights = scores.masked_fill(mask, -torch.inf).softmax(-1)
        expected = (weights @ v).transpose(1, 2).reshape(2, 5, 8)
        torch.testing.assert_close(layer(x, casual_mask=True), layer.out_proj(expected))


class SamplerTests(unittest.TestCase):
    def test_strength_can_be_reset_and_never_empty(self):
        sampler = DDPMSampler(torch.Generator().manual_seed(4))
        sampler.set_inference_steps(10)
        sampler.set_strength(0.01)
        self.assertEqual(len(sampler.timesteps), 1)
        sampler.set_strength(0.5)
        self.assertEqual(len(sampler.timesteps), 5)
        sampler.set_strength(1)
        self.assertEqual(len(sampler.timesteps), 10)
        x = torch.zeros(1, 4, 2, 2)
        noisy = sampler.add_noise(x, sampler.timesteps[0])
        for timestep in sampler.timesteps:
            noisy = sampler.step(timestep, noisy, torch.zeros_like(noisy))
        self.assertTrue(torch.isfinite(noisy).all())


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        return {"input_ids": [[1] * 77 for _ in texts]}


class FakeClip(nn.Module):
    def forward(self, tokens):
        return tokens.float().unsqueeze(-1)


class FakeDiffusion(nn.Module):
    def forward(self, latents, context, time):
        return torch.zeros_like(latents)


class FakeEncoder(nn.Module):
    def forward(self, image, noise):
        return noise * 0


class FakeDecoder(nn.Module):
    def forward(self, latents):
        return F.interpolate(latents[:, :3], scale_factor=8, mode="nearest")


class PipelineTests(unittest.TestCase):
    def test_text_and_image_paths_are_reproducible(self):
        models = {
            "clip": FakeClip(),
            "diffusion": FakeDiffusion(),
            "encoder": FakeEncoder(),
            "decoder": FakeDecoder(),
        }
        for image in (None, Image.new("L", (32, 32))):
            kwargs = dict(
                prompt="test", input_image=image, models=models,
                tokenizer=FakeTokenizer(), device="cpu", seed=42,
                n_inference_steps=2, strength=0.1,
            )
            first = pipeline.generate(**kwargs)
            second = pipeline.generate(**kwargs)
            self.assertEqual(first.shape, (512, 512, 3))
            self.assertTrue((first == second).all())


if __name__ == "__main__":
    unittest.main()
