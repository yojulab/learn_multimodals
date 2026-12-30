"""Expert: Duplex VAD/ZCR Barge-in, Video-LLM Token Merge, Rectified Flow, LoRA & CHAIR/IoU Guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from shared.env_config import print_report, seed_everything


def vad_energy_zcr(frame: np.ndarray, rms_thr: float = 0.04, zcr_max: float = 0.45) -> bool:
    rms = float(np.sqrt(np.mean(frame ** 2)))
    zcr = float(np.mean(np.abs(np.diff(np.sign(frame))) > 0))
    return rms > rms_thr and zcr < zcr_max


def run_duplex_barge_in_fsm() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    t = np.linspace(0, 0.02, 320, endpoint=False, dtype=np.float32)
    silence = rng.normal(scale=0.005, size=320).astype(np.float32)
    user_voice = 0.25 * np.sin(2 * np.pi * 220.0 * t)
    frames = [silence, silence, user_voice, user_voice]

    state = "TTS_SPEAKING"
    tts_interrupted_at: int | None = None
    for idx, f in enumerate(frames):
        if state == "TTS_SPEAKING" and vad_energy_zcr(f):
            state = "USER_SPEAKING_INTERRUPTED"
            tts_interrupted_at = idx
            break
    return {"final_state": state, "tts_interrupted_at_frame": tts_interrupted_at}


def merge_spatiotemporal_tokens(video_tokens: np.ndarray, sim_threshold: float = 0.92) -> tuple[np.ndarray, float]:
    """Merge temporally redundant adjacent tokens whose cosine similarity exceeds threshold."""
    kept = [video_tokens[0]]
    for i in range(1, video_tokens.shape[0]):
        prev = kept[-1]
        curr = video_tokens[i]
        sim = float(np.dot(prev, curr) / ((np.linalg.norm(prev) * np.linalg.norm(curr)) + 1e-12))
        if sim >= sim_threshold:
            kept[-1] = 0.5 * (prev + curr)
        else:
            kept.append(curr)
    merged = np.stack(kept, axis=0)
    reduction = 1.0 - (merged.shape[0] / max(video_tokens.shape[0], 1))
    return merged, round(reduction, 4)


def rectified_flow_generate(n_steps: int = 20) -> dict[str, float]:
    """Straight-path ODE integration dx/dt = v_target(x_t) where ideal v = x1_mean - x0."""
    rng = np.random.default_rng(42)
    x0 = rng.normal(loc=0.0, scale=1.0, size=(64, 4)).astype(np.float32)
    target_mean = np.array([3.0, -2.0, 1.5, -1.0], dtype=np.float32)
    dt = 1.0 / n_steps
    xt = x0.copy()
    for _ in range(n_steps):
        # Oracle straight-path velocity toward target mode
        velocity = target_mean - x0
        xt = xt + dt * velocity
    err = float(np.linalg.norm(xt.mean(axis=0) - target_mean))
    return {"n_steps": n_steps, "final_mean_error": round(err, 6)}


def lora_param_efficiency(in_dim: int = 1024, out_dim: int = 4096, rank: int = 16) -> dict[str, Any]:
    full = in_dim * out_dim
    lora = rank * (in_dim + out_dim)
    return {
        "full_params": full,
        "lora_params": lora,
        "trainable_ratio_pct": round(100.0 * lora / full, 4),
    }


@dataclass(frozen=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float


def bbox_iou(a: BBox, b: BBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return round(inter / union if union > 1e-12 else 0.0, 4)


def chair_and_conflict_guard(
    mentioned_objects: list[str],
    gt_objects: set[str],
    ocr_color: str,
    visual_color: str,
) -> dict[str, Any]:
    hallucinated = [o for o in mentioned_objects if o not in gt_objects]
    chair_i = len(hallucinated) / max(len(mentioned_objects), 1)
    chair_s = 1.0 if hallucinated else 0.0
    modality_conflict = ocr_color.lower() != visual_color.lower()
    return {
        "hallucinated_objects": hallucinated,
        "chair_i": round(chair_i, 4),
        "chair_s": chair_s,
        "modality_conflict_detected": modality_conflict,
        "guardrail_action": "abstain_or_flag" if (hallucinated or modality_conflict) else "pass",
    }


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    rng = np.random.default_rng(42)

    duplex = run_duplex_barge_in_fsm()

    # Video-LLM token merging: 10 tokens with repeated scene blocks
    a = rng.normal(size=(16,)).astype(np.float32)
    b = rng.normal(size=(16,)).astype(np.float32)
    vid_toks = np.stack([
        a, a + 0.02 * rng.normal(size=(16,)), a,
        b, b + 0.02 * rng.normal(size=(16,)), b,
        a, a, b, b,
    ], axis=0).astype(np.float32)
    merged, reduction = merge_spatiotemporal_tokens(vid_toks, sim_threshold=0.92)

    flow = rectified_flow_generate(n_steps=20)
    lora = lora_param_efficiency(1024, 4096, rank=16)
    iou = bbox_iou(BBox(0.1, 0.1, 0.6, 0.6), BBox(0.2, 0.2, 0.7, 0.7))
    guard = chair_and_conflict_guard(
        mentioned_objects=["chart", "table", "unicorn"],
        gt_objects={"chart", "table", "bar"},
        ocr_color="red",
        visual_color="blue",
    )

    return {
        "chapter": "ch04_expert",
        "duplex_barge_in": duplex,
        "video_token_merge": {
            "original_tokens": int(vid_toks.shape[0]),
            "merged_tokens": int(merged.shape[0]),
            "compression_ratio": reduction,
        },
        "rectified_flow": flow,
        "projector_lora": lora,
        "grounding_iou": iou,
        "hallucination_guard": guard,
    }


if __name__ == "__main__":
    print_report("Ch04 Expert - Duplex, Video-LLM, Flow & Guardrails", run_expert())
