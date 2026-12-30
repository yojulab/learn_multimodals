"""Beginner: CLIP Symmetric Cross-Entropy (InfoNCE) & Zero-Shot Matching."""

from __future__ import annotations

from typing import Any

import numpy as np

from shared.env_config import print_report, seed_everything


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def clip_infonce_loss(img_emb: np.ndarray, txt_emb: np.ndarray, temperature: float = 0.2) -> float:
    logits = (_l2_normalize(img_emb) @ _l2_normalize(txt_emb).T) / temperature
    # Stable log-softmax along rows (img->txt) and cols (txt->img)
    def ce(mat: np.ndarray) -> float:
        shifted = mat - np.max(mat, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        return float(-np.mean(np.diag(log_probs)))

    return round(0.5 * (ce(logits) + ce(logits.T)), 4)


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    rng = np.random.default_rng(42)
    base = rng.normal(size=(4, 16)).astype(np.float32)
    img_emb = base + 0.05 * rng.normal(size=(4, 16)).astype(np.float32)
    txt_emb = base + 0.05 * rng.normal(size=(4, 16)).astype(np.float32)
    aligned_loss = clip_infonce_loss(img_emb, txt_emb)
    shuffled_loss = clip_infonce_loss(img_emb, txt_emb[::-1])
    return {
        "chapter": "ch03_beginner",
        "aligned_infonce_loss": aligned_loss,
        "shuffled_infonce_loss": shuffled_loss,
        "aligned_is_better": aligned_loss < shuffled_loss,
    }


if __name__ == "__main__":
    print_report("Ch03 Beginner - CLIP InfoNCE", run_beginner())
