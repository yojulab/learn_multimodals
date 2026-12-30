"""Expert: Uniform Keyframe Redundancy, VAE/KL, GAN Mode Collapse, n-gram & DP WER/CER."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from shared.env_config import print_report, seed_everything


def analyze_uniform_keyframe_redundancy(diff_threshold: float = 0.02) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    # 12 synthetic frames: mostly static scene with 2 scene cuts
    base_a = rng.uniform(0.2, 0.3, size=(16, 16))
    base_b = rng.uniform(0.7, 0.8, size=(16, 16))
    frames = [base_a + rng.normal(scale=0.002, size=(16, 16)) for _ in range(6)]
    frames += [base_b + rng.normal(scale=0.002, size=(16, 16)) for _ in range(6)]
    redundant = 0
    for i in range(1, len(frames)):
        mad = float(np.mean(np.abs(frames[i] - frames[i - 1])))
        if mad < diff_threshold:
            redundant += 1
    return {
        "total_uniform_frames": len(frames),
        "redundant_frames": redundant,
        "redundancy_ratio": round(redundant / max(len(frames) - 1, 1), 4),
    }


def gan_diversity_score(samples: np.ndarray) -> float:
    """Mean pairwise Euclidean distance normalized by sample norm."""
    n = samples.shape[0]
    if n < 2:
        return 0.0
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(float(np.linalg.norm(samples[i] - samples[j])))
    return round(float(np.mean(dists)), 4)


def ngram_precision(reference: str, hypothesis: str, n: int = 2) -> float:
    ref_tok = reference.lower().split()
    hyp_tok = hypothesis.lower().split()
    if len(hyp_tok) < n or len(ref_tok) < n:
        return 0.0
    ref_ngrams = Counter(tuple(ref_tok[i : i + n]) for i in range(len(ref_tok) - n + 1))
    hyp_ngrams = Counter(tuple(hyp_tok[i : i + n]) for i in range(len(hyp_tok) - n + 1))
    overlap = sum((hyp_ngrams & ref_ngrams).values())
    return round(overlap / max(sum(hyp_ngrams.values()), 1), 4)


def levenshtein_distance(seq_a: list[str], seq_b: list[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


def wer_cer(reference: str, hypothesis: str) -> dict[str, float]:
    ref_w, hyp_w = reference.lower().split(), hypothesis.lower().split()
    ref_c, hyp_c = list(reference.lower()), list(hypothesis.lower())
    wer = levenshtein_distance(ref_w, hyp_w) / max(len(ref_w), 1)
    cer = levenshtein_distance(ref_c, hyp_c) / max(len(ref_c), 1)
    return {"wer": round(wer, 4), "cer": round(cer, 4)}


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    rng = np.random.default_rng(42)

    kf_report = analyze_uniform_keyframe_redundancy()

    # VAE reparameterization & KL divergence
    mu = np.array([[0.5, -0.3, 0.1, 0.0]], dtype=np.float32)
    logvar = np.array([[0.1, -0.2, 0.0, 0.2]], dtype=np.float32)
    z = mu + np.exp(0.5 * logvar) * rng.normal(size=mu.shape).astype(np.float32)
    kl = float(-0.5 * np.sum(1.0 + logvar - mu ** 2 - np.exp(logvar)))

    # GAN diversity: healthy vs mode collapse
    healthy_samples = rng.normal(scale=1.0, size=(12, 8))
    collapsed_samples = np.repeat(rng.normal(size=(1, 8)), 12, axis=0) + rng.normal(scale=0.02, size=(12, 8))
    div_healthy = gan_diversity_score(healthy_samples)
    div_collapsed = gan_diversity_score(collapsed_samples)

    ref = "the quick brown fox jumps over the lazy dog"
    hyp = "the quick brown fox leaps over the lazy cat"
    bi_prec = ngram_precision(ref, hyp, n=2)
    err = wer_cer(ref, hyp)

    return {
        "chapter": "ch02_expert",
        "keyframe_redundancy": kf_report,
        "vae_sample_finite": bool(np.isfinite(z).all()),
        "vae_kl_loss": round(kl, 4),
        "gan_diversity_healthy": div_healthy,
        "gan_diversity_collapsed": div_collapsed,
        "mode_collapse_detected": div_collapsed < div_healthy * 0.1,
        "bigram_precision": bi_prec,
        "speech_metrics": err,
    }


if __name__ == "__main__":
    print_report("Ch02 Expert - Keyframe, VAE, GAN & WER/CER", run_expert())
