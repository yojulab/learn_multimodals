"""Tests for Ch03: CLIP/SigLIP, AnyRes VLM Projector, ColPali MaxSim RAG & PIL grid."""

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


def test_ch03_beginner():
    mod = _load("mm_ch03_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["aligned_is_better"] is True


def test_ch03_expert():
    mod = _load("mm_ch03_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["clip_loss"]["aligned"] < res["clip_loss"]["shuffled"]
    assert res["siglip_loss"]["aligned"] < res["siglip_loss"]["shuffled"]
    assert res["anyres_tile_count"] == 2
    assert res["projector_output_shape"] == [2, 16]
    assert res["colpali_beats_ocr"] is True
    assert (REPO_ROOT / "data/outputs/ch03_anyres_colpali.png").is_file()
