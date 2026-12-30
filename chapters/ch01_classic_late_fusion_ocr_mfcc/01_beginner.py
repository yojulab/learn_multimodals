"""Beginner: Late Fusion Soft Voting and Half-Duplex Latency Calculator."""

from __future__ import annotations

from typing import Any

import numpy as np

from shared.env_config import print_report, seed_everything


def late_fusion_soft_vote(p_vision: np.ndarray, p_text: np.ndarray, w_vision: float = 0.5) -> np.ndarray:
    return w_vision * p_vision + (1.0 - w_vision) * p_text


def half_duplex_latency_ms(stt_ms: float, llm_ms: float, tts_ms: float) -> float:
    return round(stt_ms + llm_ms + tts_ms, 2)


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    p_vision = np.array([0.7, 0.2, 0.1], dtype=np.float32)
    p_text = np.array([0.4, 0.5, 0.1], dtype=np.float32)
    fused = late_fusion_soft_vote(p_vision, p_text, w_vision=0.6)
    pred_class = int(np.argmax(fused))
    total_ms = half_duplex_latency_ms(stt_ms=320.0, llm_ms=680.0, tts_ms=410.0)
    return {
        "chapter": "ch01_beginner",
        "fused_probs": [round(float(x), 4) for x in fused],
        "predicted_class": pred_class,
        "half_duplex_total_ms": total_ms,
    }


if __name__ == "__main__":
    print_report("Ch01 Beginner - Late Fusion & Half-Duplex Latency", run_beginner())
