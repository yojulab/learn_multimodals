"""Tests for Ch01: Late Fusion, CCA, CNN-RNN/VQA, OCR Loss, real WAV MFCC, Half-Duplex."""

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


def test_ch01_beginner():
    mod = _load("mm_ch01_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["wav_sample_rate"] == 16000
    assert res["predicted_class"] == 0
    assert res["half_duplex_total_ms"] == 1410.0


def test_ch01_expert():
    mod = _load("mm_ch01_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["cca_metrics"]["top1_canonical_corr"] > 0.9
    assert len(res["cnn_rnn_vqa"]["caption_tokens"]) >= 2
    assert res["ocr_loss_report"]["row_binding_preserved_in_naive"] is False
    assert res["mfcc_finite"] is True
    assert res["mfcc_shape"][1] == 13
    assert res["half_duplex_total_ms"] == 1510.0
    assert (REPO_ROOT / "data/outputs/ch01_mfcc_fusion.json").is_file()
