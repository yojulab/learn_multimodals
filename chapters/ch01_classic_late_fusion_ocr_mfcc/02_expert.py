"""Expert: Late Fusion, SVD-based CCA, OCR Structure Loss Demo, STFT/MFCC & Half-Duplex."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.fft import dct

from shared.env_config import print_report, seed_everything


@dataclass(frozen=True)
class OCRCell:
    row: int
    col: int
    text: str


def svd_cca_top_corr(x: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> dict[str, float]:
    """Compute top canonical correlation using whitened cross-covariance SVD."""
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    n = xc.shape[0]
    cxx = (xc.T @ xc) / max(n - 1, 1) + eps * np.eye(xc.shape[1])
    cyy = (yc.T @ yc) / max(n - 1, 1) + eps * np.eye(yc.shape[1])
    cxy = (xc.T @ yc) / max(n - 1, 1)

    ex, vx = np.linalg.eigh(cxx)
    ey, vy = np.linalg.eigh(cyy)
    cxx_inv_sqrt = vx @ np.diag(1.0 / np.sqrt(np.maximum(ex, eps))) @ vx.T
    cyy_inv_sqrt = vy @ np.diag(1.0 / np.sqrt(np.maximum(ey, eps))) @ vy.T
    m = cxx_inv_sqrt @ cxy @ cyy_inv_sqrt
    svals = np.linalg.svd(m, compute_uv=False)
    return {
        "top1_canonical_corr": round(float(np.clip(svals[0], 0.0, 1.0)), 4),
        "mean_canonical_corr": round(float(np.clip(np.mean(svals[: min(2, len(svals))]), 0.0, 1.0)), 4),
    }


def demo_naive_ocr_serialization_loss() -> dict[str, Any]:
    """Show how column-major/unstructured OCR text loses (header, value) alignment."""
    cells = [
        OCRCell(0, 0, "Quarter"), OCRCell(0, 1, "Q1"), OCRCell(0, 2, "Q2"),
        OCRCell(1, 0, "Revenue"), OCRCell(1, 1, "120M"), OCRCell(1, 2, "155M"),
    ]
    # Naive column-scan serialization breaks row-level key-value binding
    naive_flat = " ".join(c.text for c in sorted(cells, key=lambda c: (c.col, c.row)))
    structured = {f"{cells[0].text}={r_label}": val for r_label, val in [("Q1", "120M"), ("Q2", "155M")]}
    return {
        "naive_ocr_stream": naive_flat,
        "structured_pairs": structured,
        "row_binding_preserved_in_naive": "Q1 120M" in naive_flat and "Revenue 120M" in naive_flat,
    }


def compute_mfcc(
    signal: np.ndarray,
    sr: int = 16000,
    frame_len: int = 400,
    hop_len: int = 160,
    n_fft: int = 512,
    n_mels: int = 26,
    n_mfcc: int = 13,
) -> np.ndarray:
    num_frames = max(1 + (len(signal) - frame_len) // hop_len, 1)
    window = np.hanning(frame_len).astype(np.float32)
    frames = np.zeros((num_frames, frame_len), dtype=np.float32)
    for i in range(num_frames):
        start = i * hop_len
        seg = signal[start : start + frame_len]
        frames[i, : len(seg)] = seg
    windowed = frames * window
    mag = np.abs(np.fft.rfft(windowed, n=n_fft))
    power = (mag ** 2) / n_fft

    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(np.array([0.0]))[0], hz_to_mel(np.array([sr / 2.0]))[0], n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            fbank[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fbank[m - 1, k] = (right - k) / max(right - center, 1)

    mel_spec = np.dot(power, fbank.T)
    log_mel = np.log(np.maximum(mel_spec, 1e-10))
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    return mfcc.astype(np.float32)


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    rng = np.random.default_rng(42)

    # Late fusion across 3 classes
    p_vis = np.array([0.65, 0.25, 0.10], dtype=np.float32)
    p_txt = np.array([0.35, 0.55, 0.10], dtype=np.float32)
    fused = 0.55 * p_vis + 0.45 * p_txt

    # SVD-based CCA on correlated synthetic modalities
    z = rng.normal(size=(120, 4))
    x = z @ rng.normal(size=(4, 6)) + 0.1 * rng.normal(size=(120, 6))
    y = z @ rng.normal(size=(4, 6)) + 0.1 * rng.normal(size=(120, 6))
    cca_metrics = svd_cca_top_corr(x, y)

    # OCR serialization loss demo
    ocr_report = demo_naive_ocr_serialization_loss()

    # Audio STFT -> Mel -> MFCC on 0.5s 440Hz + 880Hz synthetic sine wave
    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    wav = 0.6 * np.sin(2 * np.pi * 440.0 * t) + 0.3 * np.sin(2 * np.pi * 880.0 * t)
    mfcc = compute_mfcc(wav, sr=sr, n_mels=26, n_mfcc=13)

    # Half-duplex latency breakdown
    stages = {"stt_ms": 340.0, "llm_ms": 720.0, "tts_ms": 450.0}
    total_ms = round(sum(stages.values()), 2)

    return {
        "chapter": "ch01_expert",
        "late_fusion_probs": [round(float(v), 4) for v in fused],
        "late_fusion_pred": int(np.argmax(fused)),
        "cca_metrics": cca_metrics,
        "ocr_loss_report": ocr_report,
        "mfcc_shape": list(mfcc.shape),
        "mfcc_finite": bool(np.isfinite(mfcc).all()),
        "half_duplex_stages_ms": stages,
        "half_duplex_total_ms": total_ms,
    }


if __name__ == "__main__":
    print_report("Ch01 Expert - CCA, OCR Loss, MFCC & Half-Duplex", run_expert())
