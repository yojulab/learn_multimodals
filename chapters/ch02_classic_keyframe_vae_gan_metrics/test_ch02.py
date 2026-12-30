"""Tests for Ch02: Keyframe Redundancy, VAE/GAN, GPU Cost Calc, CIDEr & WER/CER."""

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


def test_ch02_beginner():
    mod = _load("mm_ch02_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["kl_standard_normal"] == 0.0
    assert res["kl_shifted_mean"] > 0.0


def test_ch02_expert():
    mod = _load("mm_ch02_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["keyframe_redundancy"]["redundancy_ratio"] > 0.7
    assert res["vae_sample_finite"] is True
    assert res["mode_collapse_detected"] is True
    assert res["gpu_cost_comparison"]["savings_pct"] > 50.0
    assert 0.0 < res["speech_metrics"]["wer"] < 0.5
    assert 0.0 < res["speech_metrics"]["cer"] < 0.5
    assert (REPO_ROOT / "data/outputs/ch02_gen_metrics.json").is_file()
