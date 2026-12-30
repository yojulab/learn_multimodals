"""Beginner demo: VAE KL divergence sanity check."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything


def kl_standard_normal(mu: np.ndarray, logvar: np.ndarray) -> float:
    return round(float(-0.5 * np.sum(1.0 + logvar - mu ** 2 - np.exp(logvar))), 4)


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    zero = np.zeros(4)
    shifted = np.array([1.0, 0.5, -0.5, 0.0])
    return {
        "kl_standard_normal": kl_standard_normal(zero, zero),
        "kl_shifted_mean": kl_standard_normal(shifted, zero),
    }


if __name__ == "__main__":
    print_report("ch02_beginner", run_beginner())
