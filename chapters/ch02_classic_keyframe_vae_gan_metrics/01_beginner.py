"""Beginner: VAE Reparameterization Trick & KL Divergence."""

from __future__ import annotations

from typing import Any

import numpy as np

from shared.env_config import print_report, seed_everything


def vae_reparameterize(mu: np.ndarray, logvar: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    std = np.exp(0.5 * logvar)
    eps = rng.normal(size=mu.shape).astype(np.float32)
    return mu + std * eps


def kl_divergence(mu: np.ndarray, logvar: np.ndarray) -> float:
    kl = -0.5 * np.sum(1.0 + logvar - mu ** 2 - np.exp(logvar), axis=-1)
    return float(np.mean(kl))


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    rng = np.random.default_rng(42)
    mu = np.zeros((4, 8), dtype=np.float32)
    logvar = np.zeros((4, 8), dtype=np.float32)
    z = vae_reparameterize(mu, logvar, rng)
    kl_zero = kl_divergence(mu, logvar)
    kl_shifted = kl_divergence(mu + 1.0, logvar)
    return {
        "chapter": "ch02_beginner",
        "z_shape": list(z.shape),
        "kl_standard_normal": round(kl_zero, 6),
        "kl_shifted_mean": round(kl_shifted, 6),
    }


if __name__ == "__main__":
    print_report("Ch02 Beginner - VAE Reparameterization & KL", run_beginner())
