"""Expert: CLIP vs SigLIP Loss, AnyRes Tiling + MLP Projector, ColPali MaxSim RAG."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from shared.env_config import print_report, seed_everything


def _norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def clip_loss(img: np.ndarray, txt: np.ndarray, temp: float = 0.2) -> float:
    logits = (_norm(img) @ _norm(txt).T) / temp
    def ce(m: np.ndarray) -> float:
        s = m - np.max(m, axis=1, keepdims=True)
        return float(-np.mean(np.diag(s - np.log(np.sum(np.exp(s), axis=1, keepdims=True)))))
    return round(0.5 * (ce(logits) + ce(logits.T)), 4)


def siglip_loss(img: np.ndarray, txt: np.ndarray, scale: float = 5.0, bias: float = -1.0) -> float:
    n = img.shape[0]
    logits = (_norm(img) @ _norm(txt).T) * scale + bias
    labels = 2.0 * np.eye(n, dtype=np.float32) - 1.0  # +1 on diagonal, -1 off-diagonal
    # log(1 + exp(-y * logit))
    loss = np.logaddexp(0.0, -labels * logits)
    return round(float(np.mean(loss)), 4)


def anyres_dynamic_tile(image: Image.Image, tile_size: int = 128, max_tiles: int = 4) -> list[np.ndarray]:
    w, h = image.size
    cols = max(1, min(int(np.ceil(w / tile_size)), max_tiles))
    rows = max(1, min(int(np.ceil(h / tile_size)), max(1, max_tiles // cols)))
    resized = image.resize((cols * tile_size, rows * tile_size))
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tiles = []
    for r in range(rows):
        for c in range(cols):
            tiles.append(arr[r * tile_size : (r + 1) * tile_size, c * tile_size : (c + 1) * tile_size, :])
    return tiles


def vision_mlp_projector(tile_features: np.ndarray, hidden_dim: int = 32, out_dim: int = 16) -> np.ndarray:
    rng = np.random.default_rng(42)
    in_dim = tile_features.shape[-1]
    w1 = rng.normal(scale=0.1, size=(in_dim, hidden_dim)).astype(np.float32)
    w2 = rng.normal(scale=0.1, size=(hidden_dim, out_dim)).astype(np.float32)
    h = tile_features @ w1
    gelu = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
    return gelu @ w2


def maxsim_score(query_tokens: np.ndarray, doc_patches: np.ndarray) -> float:
    """ColPali Late-Interaction MaxSim: sum_i max_j (q_i . d_j)."""
    sim_mat = _norm(query_tokens) @ _norm(doc_patches).T
    return float(np.sum(np.max(sim_mat, axis=1)))


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    rng = np.random.default_rng(42)

    # 1. CLIP vs SigLIP loss comparison
    base = rng.normal(size=(6, 16)).astype(np.float32)
    img_emb = base + 0.08 * rng.normal(size=(6, 16)).astype(np.float32)
    txt_emb = base + 0.08 * rng.normal(size=(6, 16)).astype(np.float32)
    clip_aligned = clip_loss(img_emb, txt_emb)
    clip_shuffled = clip_loss(img_emb, txt_emb[::-1])
    siglip_aligned = siglip_loss(img_emb, txt_emb)
    siglip_shuffled = siglip_loss(img_emb, txt_emb[::-1])

    # 2. AnyRes dynamic tiling + Vision-to-LLM MLP projector on synthetic chart image
    img = Image.new("RGB", (256, 128), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 40, 60, 110], fill=(40, 120, 220))
    draw.rectangle([90, 20, 130, 110], fill=(220, 80, 60))
    tiles = anyres_dynamic_tile(img, tile_size=128, max_tiles=4)
    tile_vecs = np.stack([t.mean(axis=(0, 1)) for t in tiles], axis=0)  # (num_tiles, 3)
    projected = vision_mlp_projector(tile_vecs, hidden_dim=32, out_dim=16)

    # 3. Naive OCR RAG vs ColPali MaxSim chart/table retrieval
    # Suppose target chart page 'page_chart_q2' has weak OCR text but strong visual patch signal
    q_toks = rng.normal(size=(4, 16)).astype(np.float32)
    doc_patches = {
        "page_text_1": rng.normal(size=(8, 16)).astype(np.float32),
        "page_text_2": rng.normal(size=(8, 16)).astype(np.float32),
        "page_chart_q2": np.vstack([
            q_toks + 0.03 * rng.normal(size=(4, 16)).astype(np.float32),
            rng.normal(size=(4, 16)).astype(np.float32),
        ]),
    }
    naive_ocr_top1 = "page_text_1"  # OCR misses unlabeled bar chart values
    colpali_scores = sorted(
        ((pid, round(maxsim_score(q_toks, mat), 4)) for pid, mat in doc_patches.items()),
        key=lambda x: (-x[1], x[0]),
    )
    colpali_top1 = colpali_scores[0][0]

    return {
        "chapter": "ch03_expert",
        "clip_loss": {"aligned": clip_aligned, "shuffled": clip_shuffled},
        "siglip_loss": {"aligned": siglip_aligned, "shuffled": siglip_shuffled},
        "anyres_tile_count": len(tiles),
        "projector_output_shape": list(projected.shape),
        "naive_ocr_top1": naive_ocr_top1,
        "colpali_maxsim_ranking": colpali_scores,
        "colpali_top1": colpali_top1,
        "colpali_beats_ocr": colpali_top1 == "page_chart_q2" and naive_ocr_top1 != "page_chart_q2",
    }


if __name__ == "__main__":
    print_report("Ch03 Expert - CLIP/SigLIP, AnyRes VLM & ColPali MaxSim", run_expert())
