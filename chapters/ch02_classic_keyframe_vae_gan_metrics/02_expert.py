"""Expert demo: Keyframe redundancy, VAE/GAN mode collapse, GPU cost calculator, BLEU/CIDEr-TFIDF & WER/CER."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_caption_asr_eval, load_video_keyframes, save_output_json


def _edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


def compute_wer_cer(ref: str, hyp: str) -> dict[str, float]:
    rw, hw = ref.split(), hyp.split()
    wer = _edit_distance(rw, hw) / max(len(rw), 1)
    rc, hc = ref.replace(" ", ""), hyp.replace(" ", "")
    cer = _edit_distance(rc, hc) / max(len(rc), 1)
    return {"wer": round(wer, 4), "cer": round(cer, 4)}


def compute_cider_tfidf(ref: str, hyp: str) -> float:
    rt, ht = Counter(ref.split()), Counter(hyp.split())
    vocab = set(rt) | set(ht)
    dot = sum(rt[w] * ht[w] for w in vocab)
    nr = math.sqrt(sum(v * v for v in rt.values()))
    nh = math.sqrt(sum(v * v for v in ht.values()))
    return round(dot / max(nr * nh, 1e-9), 4)


def gpu_cost_calculator(num_modalities: int = 4, gpu_hour_usd: float = 2.5) -> dict[str, Any]:
    """Compare separate full retraining per modality pair vs shared projector architecture."""
    separate_pairs = num_modalities * (num_modalities - 1) // 2
    separate_gpu_hours = separate_pairs * 120.0
    shared_projector_gpu_hours = num_modalities * 18.0 + 40.0
    savings_pct = (1.0 - shared_projector_gpu_hours / separate_gpu_hours) * 100.0
    return {
        "num_modalities": num_modalities,
        "separate_retrain_cost_usd": round(separate_gpu_hours * gpu_hour_usd, 2),
        "shared_projector_cost_usd": round(shared_projector_gpu_hours * gpu_hour_usd, 2),
        "savings_pct": round(savings_pct, 2),
    }


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    rng = np.random.default_rng(42)
    frames, _ = load_video_keyframes()
    eval_data = load_caption_asr_eval()

    with measure_latency("ch02_gen_metrics") as timer:
        sims = [float(frames[i] @ frames[i + 1]) for i in range(len(frames) - 1)]
        redundant = sum(1 for s in sims if s > 0.95)
        redundancy_ratio = round(redundant / max(len(sims), 1), 4)

        # VAE reparameterization
        mu = np.zeros(8)
        logvar = np.full(8, -0.2)
        z = mu + np.exp(0.5 * logvar) * rng.normal(size=8)

        # GAN mode collapse check (low pairwise diversity)
        collapsed = np.tile(rng.normal(size=(1, 8)), (16, 1)) + rng.normal(scale=0.01, size=(16, 8))
        mode_std = float(np.mean(np.std(collapsed, axis=0)))
        mode_collapse_detected = mode_std < 0.05

        speech_metrics = compute_wer_cer(eval_data["asr_reference"], eval_data["asr_hypothesis"])
        cider_score = compute_cider_tfidf(eval_data["caption_reference"], eval_data["caption_hypothesis"])
        cost_report = gpu_cost_calculator(num_modalities=4, gpu_hour_usd=2.5)

    result = {
        "keyframe_redundancy": {
            "num_frames": int(frames.shape[0]),
            "redundant_pairs": redundant,
            "redundancy_ratio": redundancy_ratio,
        },
        "vae_sample_finite": bool(np.isfinite(z).all()),
        "mode_collapse_std": round(mode_std, 4),
        "mode_collapse_detected": mode_collapse_detected,
        "speech_metrics": speech_metrics,
        "cider_tfidf": cider_score,
        "gpu_cost_comparison": cost_report,
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch02_gen_metrics.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch02_expert", run_expert())
