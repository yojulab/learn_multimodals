"""Tests for Ch04: Duplex VAD, Video-LLM Token Merge, Rectified Flow, LoRA & Guardrails."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ch04_beginner():
    mod = _load("mm_ch04_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["final_state"] == "BARGE_IN_INTERRUPTED"


def test_ch04_expert():
    mod = _load("mm_ch04_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["duplex_barge_in"]["final_state"] == "USER_SPEAKING_INTERRUPTED"
    assert res["video_token_merge"]["merged_tokens"] < res["video_token_merge"]["original_tokens"]
    assert res["rectified_flow"]["final_mean_error"] < 1e-4
    assert res["projector_lora"]["trainable_ratio_pct"] < 5.0
    assert 0.0 < res["grounding_iou"] < 1.0
    assert res["hallucination_guard"]["modality_conflict_detected"] is True
    assert res["hallucination_guard"]["guardrail_action"] == "abstain_or_flag"
    assert (REPO_ROOT / "data/outputs/ch04_multimodal_guard.json").is_file()
