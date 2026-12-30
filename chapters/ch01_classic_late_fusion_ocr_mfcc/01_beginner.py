"""Beginner demo: Late Fusion soft voting & half-duplex voice latency."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_voice_wav


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    sr, samples = load_voice_wav()
    p_vision = np.array([0.75, 0.20, 0.05])
    p_text = np.array([0.60, 0.30, 0.10])
    fused = 0.55 * p_vision + 0.45 * p_text
    latency_ms = 320.0 + 580.0 + 510.0  # ASR + LLM + TTS half-duplex
    return {
        "wav_sample_rate": sr,
        "wav_duration_sec": round(len(samples) / sr, 2),
        "fused_probs": [round(float(x), 4) for x in fused],
        "predicted_class": int(np.argmax(fused)),
        "half_duplex_total_ms": latency_ms,
    }


if __name__ == "__main__":
    print_report("ch01_beginner", run_beginner())
