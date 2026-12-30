"""Deterministic offline lecture datasets for learn_multimodals.

Generates and loads:
- data/vision_docs/gauge_and_chart_table.png & doc_layout_cells.json
- data/audio/factory_voice_command.wav (16kHz mono PCM via stdlib wave)
- data/video_eval/work_video_keyframes.npz & caption_asr_eval.json
- data/README.md
"""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
VISION_DIR = DATA_DIR / "vision_docs"
AUDIO_DIR = DATA_DIR / "audio"
VIDEO_DIR = DATA_DIR / "video_eval"
OUTPUTS_DIR = DATA_DIR / "outputs"

COMPOSITE_IMG_PATH = VISION_DIR / "gauge_and_chart_table.png"
LAYOUT_CELLS_PATH = VISION_DIR / "doc_layout_cells.json"
VOICE_WAV_PATH = AUDIO_DIR / "factory_voice_command.wav"
VIDEO_NPZ_PATH = VIDEO_DIR / "work_video_keyframes.npz"
CAPTION_ASR_PATH = VIDEO_DIR / "caption_asr_eval.json"
DATA_README_PATH = DATA_DIR / "README.md"


def _create_gauge_chart_table_image(path: Path) -> None:
    """Render a clean 640x320 composite image containing a gauge, bar chart, and table."""
    img = Image.new("RGB", (640, 320), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    # Panel 1: Pressure Gauge (left)
    draw.rectangle([16, 16, 200, 304], fill=(255, 255, 255), outline=(148, 163, 184), width=2)
    draw.ellipse([36, 60, 180, 204], outline=(30, 41, 59), width=4, fill=(241, 245, 249))
    draw.arc([44, 68, 172, 196], start=180, end=300, fill=(34, 197, 94), width=6)
    draw.arc([44, 68, 172, 196], start=300, end=360, fill=(239, 68, 68), width=6)
    # Needle pointing to red zone (high pressure ~ 85 bar)
    draw.line([(108, 132), (160, 102)], fill=(220, 38, 38), width=4)
    draw.ellipse([102, 126, 114, 138], fill=(15, 23, 42))
    draw.text((40, 224), "GAUGE: 85 bar (HIGH)", fill=(185, 28, 28))
    draw.text((40, 248), "LIMIT: 70 bar", fill=(51, 65, 85))

    # Panel 2: Bar Chart (middle)
    draw.rectangle([216, 16, 420, 304], fill=(255, 255, 255), outline=(148, 163, 184), width=2)
    draw.text((232, 30), "LATENCY (ms)", fill=(15, 23, 42))
    bars = [("Q1", 60, (59, 130, 246)), ("Q2", 95, (59, 130, 246)), ("Q3", 130, (245, 158, 11)), ("Q4", 165, (239, 68, 68))]
    for idx, (label, h, color) in enumerate(bars):
        x0 = 236 + idx * 42
        y1 = 250
        y0 = y1 - h
        draw.rectangle([x0, y0, x0 + 28, y1], fill=color, outline=(30, 41, 59))
        draw.text((x0 + 4, 258), label, fill=(30, 41, 59))

    # Panel 3: Metric Table (right)
    draw.rectangle([436, 16, 624, 304], fill=(255, 255, 255), outline=(148, 163, 184), width=2)
    draw.rectangle([436, 16, 624, 52], fill=(30, 41, 59))
    draw.text((448, 28), "UNIT | VAL | OK", fill=(255, 255, 255))
    rows = [("P-01", "85 bar", "NO"), ("P-02", "42 bar", "YES"), ("P-03", "58 bar", "YES"), ("P-04", "63 bar", "YES")]
    for r_idx, (u, v, ok) in enumerate(rows):
        y = 66 + r_idx * 48
        draw.line([(436, y + 36), (624, y + 36)], fill=(203, 213, 225), width=1)
        color = (185, 28, 28) if ok == "NO" else (21, 128, 61)
        draw.text((448, y + 8), f"{u} | {v} | {ok}", fill=color)

    img.save(path, format="PNG")


def _build_layout_cells() -> dict[str, Any]:
    return {
        "image": "gauge_and_chart_table.png",
        "size": [640, 320],
        "table_rows": [
            {"row": 0, "cols": ["UNIT", "VAL", "OK"], "bbox": [436, 16, 624, 52]},
            {"row": 1, "cols": ["P-01", "85 bar", "NO"], "bbox": [436, 66, 624, 102]},
            {"row": 2, "cols": ["P-02", "42 bar", "YES"], "bbox": [436, 114, 624, 150]},
            {"row": 3, "cols": ["P-03", "58 bar", "YES"], "bbox": [436, 162, 624, 198]},
            {"row": 4, "cols": ["P-04", "63 bar", "YES"], "bbox": [436, 210, 624, 246]},
        ],
        "ocr_naive_stream": ["UNIT", "P-01", "P-02", "VAL", "85 bar", "42 bar", "OK", "NO", "YES"],
        "ground_truth_bbox_p01_gauge": [36, 60, 180, 204],
        "predicted_bbox_p01_gauge": [48, 72, 188, 210],
    }


def _create_factory_voice_wav(path: Path, sample_rate: int = 16000) -> None:
    """Create a 2.0s deterministic 16kHz mono PCM wav: silence, speech-like formants, noise, barge-in."""
    rng = np.random.default_rng(42)
    n_total = sample_rate * 2
    t = np.arange(n_total, dtype=np.float64) / sample_rate
    sig = np.zeros(n_total, dtype=np.float64)

    # 0.00 - 0.30s: low background noise (silence)
    sig[: int(0.3 * sample_rate)] = rng.normal(0.0, 0.005, size=int(0.3 * sample_rate))

    # 0.30 - 0.90s: first voice command (formant-like harmonic mix)
    s1, e1 = int(0.3 * sample_rate), int(0.9 * sample_rate)
    t1 = t[s1:e1]
    sig[s1:e1] = 0.35 * np.sin(2 * math.pi * 220 * t1) + 0.25 * np.sin(2 * math.pi * 440 * t1) + 0.12 * np.sin(2 * math.pi * 880 * t1)

    # 0.90 - 1.30s: silence / assistant speaking window
    s2, e2 = int(0.9 * sample_rate), int(1.3 * sample_rate)
    sig[s2:e2] = rng.normal(0.0, 0.006, size=e2 - s2)

    # 1.30 - 1.80s: loud barge-in interruption segment
    s3, e3 = int(1.3 * sample_rate), int(1.8 * sample_rate)
    t3 = t[s3:e3]
    sig[s3:e3] = 0.55 * np.sin(2 * math.pi * 310 * t3) + 0.30 * np.sin(2 * math.pi * 620 * t3) + rng.normal(0.0, 0.02, size=e3 - s3)

    # 1.80 - 2.00s: trailing silence
    s4 = int(1.8 * sample_rate)
    sig[s4:] = rng.normal(0.0, 0.005, size=n_total - s4)

    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm.tolist()))


def _create_video_keyframes_npz(path: Path) -> None:
    """Create 12 video frames of 64-dim patch embeddings with high redundancy across adjacent frames."""
    rng = np.random.default_rng(42)
    base_a = rng.normal(size=64)
    base_b = rng.normal(size=64)
    frames = []
    for i in range(12):
        base = base_a if i < 8 else base_b
        noise = rng.normal(scale=0.03, size=64)
        vec = base + noise
        vec /= np.linalg.norm(vec)
        frames.append(vec.astype(np.float32))
    arr = np.stack(frames)
    detector_events = np.array([0, 0, 0, 1, 1, 0, 0, 0, 2, 2, 2, 0], dtype=np.int32)
    np.savez(path, frames=arr, detector_events=detector_events)


def _build_caption_asr_eval() -> dict[str, Any]:
    return {
        "asr_reference": "압력 밸브 p01 수치가 85 바 초과 경고를 보입니다",
        "asr_hypothesis": "압력 밸브 p01 수치가 80 바 초과 경고를 보입니다",
        "caption_reference": "붉은 바늘의 압력 게이지가 고압 구간을 가리키고 있으며 P-01 상태는 NO 입니다",
        "caption_hypothesis": "붉은 바늘의 압력 게이지가 고압 구간을 가리키고 있으며 옆에는 헬리콥터와 강아지가 보입니다",
        "scene_objects_gt": ["gauge", "needle", "bar_chart", "table", "warning_label"],
        "caption_objects_pred": ["gauge", "needle", "warning_label", "helicopter", "dog"],
        "ocr_text_value": "85 bar (NO)",
        "vlm_caption_value": "42 bar (OK)",
    }


def _build_data_readme() -> str:
    return """# `data/` — `learn_multimodals` 오프라인 실습 데이터셋

모든 파일은 `python3 -m shared.lecture_data` 로 결정론적으로 생성/검증됩니다 (`seed=42`, 네트워크 불필요).

| 경로 | 용도 | Git 추적 |
| :--- | :--- | :--- |
| `vision_docs/gauge_and_chart_table.png` | 게이지·막대차트·표 복합 이미지 (ch03/ch04) | 추적 |
| `vision_docs/doc_layout_cells.json` | 표 셀 좌표·OCR 직렬화 스트림·IoU 박스 (ch01/ch03/ch04) | 추적 |
| `audio/factory_voice_command.wav` | 16kHz 모노 PCM 음성 명령 + Barge-in 구간 (ch01/ch04) | 추적 |
| `video_eval/work_video_keyframes.npz` | 12프레임 비디오 패치 시퀀스 & 검출 이벤트 (ch02/ch04) | 추적 |
| `video_eval/caption_asr_eval.json` | ASR WER/CER, CHAIR 환각, 모달리티 충돌 평가셋 (ch02/ch04) | 추적 |
| `outputs/` | 챕터 실행 산출물 (`ch01_mfcc_fusion.json` ~ `ch04_multimodal_guard.json`, `ch03_anyres_colpali.png`) | `.gitignore` |
"""


def ensure_all_datasets(force: bool = False) -> dict[str, str]:
    VISION_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if force or not COMPOSITE_IMG_PATH.exists():
        _create_gauge_chart_table_image(COMPOSITE_IMG_PATH)
    if force or not LAYOUT_CELLS_PATH.exists():
        LAYOUT_CELLS_PATH.write_text(json.dumps(_build_layout_cells(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if force or not VOICE_WAV_PATH.exists():
        _create_factory_voice_wav(VOICE_WAV_PATH)
    if force or not VIDEO_NPZ_PATH.exists():
        _create_video_keyframes_npz(VIDEO_NPZ_PATH)
    if force or not CAPTION_ASR_PATH.exists():
        CAPTION_ASR_PATH.write_text(json.dumps(_build_caption_asr_eval(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if force or not DATA_README_PATH.exists():
        DATA_README_PATH.write_text(_build_data_readme(), encoding="utf-8")

    return {
        "composite_image": str(COMPOSITE_IMG_PATH),
        "layout_cells": str(LAYOUT_CELLS_PATH),
        "voice_wav": str(VOICE_WAV_PATH),
        "video_keyframes": str(VIDEO_NPZ_PATH),
        "caption_asr_eval": str(CAPTION_ASR_PATH),
        "data_readme": str(DATA_README_PATH),
    }


def load_layout_cells() -> dict[str, Any]:
    ensure_all_datasets()
    return json.loads(LAYOUT_CELLS_PATH.read_text(encoding="utf-8"))


def load_voice_wav() -> tuple[int, np.ndarray]:
    ensure_all_datasets()
    with wave.open(str(VOICE_WAV_PATH), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return sr, samples


def load_video_keyframes() -> tuple[np.ndarray, np.ndarray]:
    ensure_all_datasets()
    data = np.load(VIDEO_NPZ_PATH)
    return data["frames"], data["detector_events"]


def load_caption_asr_eval() -> dict[str, Any]:
    ensure_all_datasets()
    return json.loads(CAPTION_ASR_PATH.read_text(encoding="utf-8"))


def save_output_json(filename: str, payload: dict[str, Any]) -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUTS_DIR / filename
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    paths = ensure_all_datasets(force=True)
    print(json.dumps({"repo": "learn_multimodals", "generated": paths}, ensure_ascii=False, indent=2))
