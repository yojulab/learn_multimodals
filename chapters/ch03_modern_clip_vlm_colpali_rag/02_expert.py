"""Expert demo: Cross-Attention, CLIP vs SigLIP, AnyRes tiling + MLP projector, ColPali MaxSim & PIL grid output."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import COMPOSITE_IMG_PATH, OUTPUTS_DIR, ensure_all_datasets


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def clip_infonce_loss(logits: np.ndarray) -> float:
    labels = np.arange(logits.shape[0])
    p_i2t = _softmax(logits, axis=1)
    p_t2i = _softmax(logits.T, axis=1)
    l_i2t = -np.mean(np.log(np.maximum(p_i2t[labels, labels], 1e-12)))
    l_t2i = -np.mean(np.log(np.maximum(p_t2i[labels, labels], 1e-12)))
    return round(float(0.5 * (l_i2t + l_t2i)), 4)


def siglip_loss(logits: np.ndarray) -> float:
    n = logits.shape[0]
    targets = np.full((n, n), -1.0)
    np.fill_diagonal(targets, 1.0)
    return round(float(np.mean(np.log1p(np.exp(-targets * logits)))), 4)


def colpali_maxsim(query_tokens: np.ndarray, doc_patches: np.ndarray) -> float:
    """Late-interaction MaxSim = sum_i max_j (q_i . d_j)."""
    sim = query_tokens @ doc_patches.T
    return round(float(np.sum(np.max(sim, axis=1))), 4)


def _save_anyres_colpali_grid(img: Image.Image, tiles: list[Image.Image], patch_scores: list[float], out_path: Path) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (680, 420), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), "AnyRes 2-Tile Split & ColPali MaxSim Heatmap Preview", fill=(15, 23, 42))

    # Top row: original resized
    orig_thumb = img.resize((320, 160))
    canvas.paste(orig_thumb, (16, 36))
    draw.rectangle([16, 36, 336, 196], outline=(30, 41, 59), width=2)
    draw.text((16, 202), "Original (640x320)", fill=(51, 65, 85))

    # Bottom row: 2 AnyRes tiles with score overlay
    for idx, tile in enumerate(tiles):
        tx = 16 + idx * 332
        t_thumb = tile.resize((316, 160))
        canvas.paste(t_thumb, (tx, 232))
        border_col = (220, 38, 38) if idx == int(np.argmax(patch_scores)) else (100, 116, 139)
        draw.rectangle([tx, 232, tx + 316, 392], outline=border_col, width=4)
        draw.text((tx + 6, 396), f"Tile {idx} | MaxSim={patch_scores[idx]:.3f}", fill=border_col)

    canvas.save(out_path, format="PNG")


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    ensure_all_datasets()
    rng = np.random.default_rng(42)
    img = Image.open(COMPOSITE_IMG_PATH).convert("RGB")
    w, h = img.size

    with measure_latency("ch03_anyres_colpali") as timer:
        # 1) AnyRes 2-tile dynamic split + MLP projector
        tiles = [img.crop((0, 0, w // 2, h)), img.crop((w // 2, 0, w, h))]
        tile_feats = np.stack([np.asarray(t.resize((16, 16)), dtype=np.float32).mean(axis=(0, 1)) for t in tiles])
        tile_feats /= np.maximum(np.linalg.norm(tile_feats, axis=1, keepdims=True), 1e-6)
        w1 = rng.normal(scale=0.3, size=(3, 8))
        w2 = rng.normal(scale=0.3, size=(8, 16))
        proj_out = np.maximum(0.0, tile_feats @ w1) @ w2

        # 2) CLIP vs SigLIP on aligned vs shuffled pairs
        img_e = rng.normal(size=(8, 16))
        img_e /= np.linalg.norm(img_e, axis=1, keepdims=True)
        txt_e = img_e + rng.normal(scale=0.12, size=(8, 16))
        txt_e /= np.linalg.norm(txt_e, axis=1, keepdims=True)
        aligned_logits = (img_e @ txt_e.T) * 6.0
        shuffled_logits = aligned_logits[:, rng.permutation(8)]

        clip_al, clip_sh = clip_infonce_loss(aligned_logits), clip_infonce_loss(shuffled_logits)
        sig_al, sig_sh = siglip_loss(aligned_logits), siglip_loss(shuffled_logits)

        # 3) ColPali MaxSim vs naive OCR score
        q_tok = rng.normal(size=(4, 16))
        q_tok /= np.linalg.norm(q_tok, axis=1, keepdims=True)
        d_target = q_tok + rng.normal(scale=0.08, size=(4, 16))
        d_target /= np.linalg.norm(d_target, axis=1, keepdims=True)
        d_noise = rng.normal(size=(4, 16))
        d_noise /= np.linalg.norm(d_noise, axis=1, keepdims=True)
        ms_target = colpali_maxsim(q_tok, d_target)
        ms_noise = colpali_maxsim(q_tok, d_noise)
        ocr_score = 1.2

        # 4) Cross-attention visual-text context output
        attn = _softmax(q_tok @ proj_out.T, axis=-1)
        cross_ctx_norm = round(float(np.linalg.norm(attn @ proj_out)), 4)

        out_img = OUTPUTS_DIR / "ch03_anyres_colpali.png"
        _save_anyres_colpali_grid(img, tiles, [ms_target, ms_noise], out_img)

    return {
        "image_size": [w, h],
        "clip_loss": {"aligned": clip_al, "shuffled": clip_sh},
        "siglip_loss": {"aligned": sig_al, "shuffled": sig_sh},
        "anyres_tile_count": len(tiles),
        "projector_output_shape": list(proj_out.shape),
        "cross_attn_context_norm": cross_ctx_norm,
        "colpali_maxsim_target": ms_target,
        "colpali_maxsim_noise": ms_noise,
        "colpali_beats_ocr": ms_target > ocr_score,
        "output_image": str(out_img.relative_to(_REPO_ROOT)),
        "elapsed_ms": timer["ms"],
    }


if __name__ == "__main__":
    print_report("ch03_expert", run_expert())
