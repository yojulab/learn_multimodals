"""Beginner demo: Image-text cosine similarity alignment check."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    rng = np.random.default_rng(42)
    img_embs = rng.normal(size=(4, 16))
    img_embs /= np.linalg.norm(img_embs, axis=1, keepdims=True)
    txt_embs = img_embs + rng.normal(scale=0.1, size=(4, 16))
    txt_embs /= np.linalg.norm(txt_embs, axis=1, keepdims=True)
    sim = img_embs @ txt_embs.T
    aligned_mean = float(np.mean(np.diag(sim)))
    off_diag = float(np.mean(sim - np.eye(4) * sim))
    return {
        "aligned_mean_sim": round(aligned_mean, 4),
        "off_diag_mean_sim": round(off_diag, 4),
        "aligned_is_better": aligned_mean > off_diag,
    }


if __name__ == "__main__":
    print_report("ch03_beginner", run_beginner())
