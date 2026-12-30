"""Beginner demo: Minimal full-duplex Barge-in state machine."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    state = "ASSISTANT_SPEAKING"
    user_energy_db = -18.0  # loud speech interrupts assistant
    if state == "ASSISTANT_SPEAKING" and user_energy_db > -30.0:
        state = "BARGE_IN_INTERRUPTED"
    return {
        "user_energy_db": user_energy_db,
        "final_state": state,
    }


if __name__ == "__main__":
    print_report("ch04_beginner", run_beginner())
