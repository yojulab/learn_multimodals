"""Expert demo: CCA, CNN-RNN captioning & early VQA pipeline, OCR layout loss, real .wav STFT/MFCC & half-duplex latency."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import dct

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_layout_cells, load_voice_wav, save_output_json


def svd_cca(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    cxx = (xc.T @ xc) / len(x) + 1e-4 * np.eye(x.shape[1])
    cyy = (yc.T @ yc) / len(y) + 1e-4 * np.eye(y.shape[1])
    cxy = (xc.T @ yc) / len(x)
    ux, sx, _ = np.linalg.svd(cxx)
    uy, sy, _ = np.linalg.svd(cyy)
    ix = ux @ np.diag(1.0 / np.sqrt(sx)) @ ux.T
    iy = uy @ np.diag(1.0 / np.sqrt(sy)) @ uy.T
    _, s, _ = np.linalg.svd(ix @ cxy @ iy)
    return {"top1_canonical_corr": round(float(np.clip(s[0], 0.0, 1.0)), 4)}


def cnn_rnn_caption_and_vqa_demo(rng: np.random.Generator) -> dict[str, Any]:
    """Minimal classic CNN-feature -> GRU-style step captioning & early bilinear VQA."""
    vocab = ["<BOS>", "pressure", "gauge", "high", "alert", "<EOS>"]
    img_feat = rng.normal(size=(8,))
    # Greedy decoding loop (simulated hidden state update h_t = tanh(W_h h_{t-1} + W_v v))
    w_h = rng.normal(scale=0.2, size=(8, 8))
    w_out = rng.normal(scale=0.5, size=(8, len(vocab)))
    h = np.tanh(img_feat)
    tokens = ["<BOS>"]
    for _ in range(4):
        h = np.tanh(w_h @ h + 0.5 * img_feat)
        logits = h @ w_out
        idx = int(np.argmax(logits))
        tok = vocab[idx]
        tokens.append(tok)
        if tok == "<EOS>":
            break
    # Early VQA: elementwise product (Hadamard fusion) of visual & question embeddings
    q_feat = rng.normal(size=(8,))
    joint = img_feat * q_feat
    vqa_answer = "YES" if float(np.sum(joint)) > 0 else "NO"
    return {"caption_tokens": tokens, "vqa_joint_dim": int(joint.shape[0]), "vqa_answer": vqa_answer}


def extract_mfcc_from_wav(sr: int, samples: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
    """Compute STFT -> Mel-like triangular filterbank -> log -> DCT-II MFCC."""
    frame_len = int(0.025 * sr)  # 400 samples @ 16kHz
    hop = int(0.010 * sr)        # 160 samples
    win = np.hanning(frame_len)
    frames = []
    for start in range(0, len(samples) - frame_len, hop):
        frames.append(samples[start : start + frame_len] * win)
    frame_mat = np.stack(frames)
    mag = np.abs(np.fft.rfft(frame_mat, n=512)) ** 2
    n_bins = mag.shape[1]
    n_mels = 26
    edges = np.linspace(0, n_bins - 1, n_mels + 2).astype(int)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        lo, mid, hi = edges[m - 1], max(edges[m], edges[m - 1] + 1), max(edges[m + 1], edges[m] + 2)
        hi = min(hi, n_bins - 1)
        for k in range(lo, mid):
            fb[m - 1, k] = (k - lo) / max(mid - lo, 1)
        for k in range(mid, hi):
            fb[m - 1, k] = (hi - k) / max(hi - mid, 1)
    mel_energy = np.log(np.maximum(mag @ fb.T, 1e-10))
    return dct(mel_energy, type=2, axis=1, norm="ortho")[:, :n_mfcc]


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    rng = np.random.default_rng(42)
    layout = load_layout_cells()
    sr, samples = load_voice_wav()

    with measure_latency("ch01_mfcc_fusion") as timer:
        z = rng.normal(size=(120, 4))
        x = z + rng.normal(scale=0.1, size=(120, 4))
        y = z @ rng.normal(size=(4, 4)) + rng.normal(scale=0.1, size=(120, 4))
        cca_metrics = svd_cca(x, y)

        classic_seq = cnn_rnn_caption_and_vqa_demo(rng)

        naive = layout["ocr_naive_stream"]
        row_binding_preserved = naive[:3] == ["UNIT", "VAL", "OK"] and naive[3:6] == ["P-01", "85 bar", "NO"]
        ocr_loss_report = {
            "naive_stream_preview": naive[:6],
            "row_binding_preserved_in_naive": row_binding_preserved,
            "structured_table_rows": len(layout["table_rows"]),
        }

        mfcc = extract_mfcc_from_wav(sr, samples, n_mfcc=13)
        half_duplex_total_ms = 350.0 + 620.0 + 540.0

    result = {
        "cca_metrics": cca_metrics,
        "cnn_rnn_vqa": classic_seq,
        "ocr_loss_report": ocr_loss_report,
        "wav_sample_rate": sr,
        "wav_num_samples": int(len(samples)),
        "mfcc_shape": list(mfcc.shape),
        "mfcc_finite": bool(np.isfinite(mfcc).all()),
        "half_duplex_total_ms": half_duplex_total_ms,
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch01_mfcc_fusion.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch01_expert", run_expert())
