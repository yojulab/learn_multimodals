"""Beginner: Energy VAD & Full-Duplex Barge-in State Machine."""

from __future__ import annotations

from typing import Any

import numpy as np

from shared.env_config import print_report, seed_everything


def detect_speech_energy(frame: np.ndarray, threshold: float = 0.05) -> bool:
    rms = float(np.sqrt(np.mean(frame ** 2)))
    return rms > threshold


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    state = "TTS_SPEAKING"
    silence_frame = np.zeros(160, dtype=np.float32)
    speech_frame = np.full(160, 0.2, dtype=np.float32)

    events = []
    for idx, frame in enumerate([silence_frame, silence_frame, speech_frame]):
        is_speech = detect_speech_energy(frame)
        if state == "TTS_SPEAKING" and is_speech:
            state = "BARGE_IN_INTERRUPTED"
            events.append(f"frame_{idx}:interrupt_tts")
        else:
            events.append(f"frame_{idx}:continue")

    return {
        "chapter": "ch04_beginner",
        "final_state": state,
        "events": events,
    }


if __name__ == "__main__":
    print_report("Ch04 Beginner - VAD Barge-in", run_beginner())
