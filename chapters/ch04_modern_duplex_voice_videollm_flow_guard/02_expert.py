"""Expert demo: Real WAV VAD + Barge-in FSM, Video-LLM token merge, Rectified Flow, Projector LoRA step, CHAIR/IoU & conflict guard."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_caption_asr_eval, load_layout_cells, load_video_keyframes, load_voice_wav, save_output_json


def vad_barge_in_fsm(sr: int, samples: np.ndarray, rms_threshold: float = 0.08) -> dict[str, Any]:
    win = int(0.1 * sr)  # 100ms chunks
    state = "LISTENING"
    transitions: list[str] = []
    speech_chunks = 0
    for idx, start in enumerate(range(0, len(samples), win)):
        chunk = samples[start : start + win]
        rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
        is_speech = rms > rms_threshold
        if is_speech:
            speech_chunks += 1
        if idx == 10:  # assistant starts speaking around 1.0s
            state = "ASSISTANT_SPEAKING"
            transitions.append(f"t={idx/10:.1f}s:ASSISTANT_SPEAKING")
        if state == "ASSISTANT_SPEAKING" and is_speech:
            state = "USER_SPEAKING_INTERRUPTED"
            transitions.append(f"t={idx/10:.1f}s:USER_SPEAKING_INTERRUPTED(rms={rms:.3f})")
    return {
        "speech_chunks": speech_chunks,
        "transitions": transitions,
        "final_state": state,
    }


def video_token_merge(frames: np.ndarray, detector_events: np.ndarray, sim_thresh: float = 0.95) -> dict[str, Any]:
    kept_indices = [0]
    for i in range(1, len(frames)):
        sim = float(frames[i] @ frames[kept_indices[-1]])
        if sim < sim_thresh or detector_events[i] != detector_events[kept_indices[-1]]:
            kept_indices.append(i)
    return {
        "original_tokens": int(frames.shape[0]),
        "merged_tokens": len(kept_indices),
        "kept_indices": kept_indices,
        "event_summary": {str(int(k)): int(np.sum(detector_events == k)) for k in np.unique(detector_events)},
    }


def rectified_flow_demo(steps: int = 20) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    x0 = rng.normal(size=(8,))
    x1 = np.ones((8,)) * 2.0
    dt = 1.0 / steps
    x = x0.copy()
    for _ in range(steps):
        v = x1 - x0  # straight-line velocity field
        x = x + dt * v
    return {"steps": steps, "final_mean_error": round(float(np.mean(np.abs(x - x1))), 8)}


def projector_lora_step(dim: int = 128, rank: int = 2, lr: float = 0.01) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    w_frozen = rng.normal(scale=0.1, size=(dim, dim))
    a = rng.normal(scale=0.05, size=(dim, rank))
    b = np.zeros((rank, dim))
    x = rng.normal(size=(4, dim))
    target = rng.normal(size=(4, dim))

    out_before = x @ (w_frozen + a @ b)
    loss_before = float(np.mean((out_before - target) ** 2))
    grad = 2.0 * (out_before - target) / out_before.size
    grad_b = (x @ a).T @ grad
    grad_a = x.T @ (grad @ b.T)
    a -= lr * grad_a
    b -= lr * grad_b
    out_after = x @ (w_frozen + a @ b)
    loss_after = float(np.mean((out_after - target) ** 2))

    frozen_params = w_frozen.size
    trainable_params = a.size + b.size
    return {
        "trainable_ratio_pct": round(100.0 * trainable_params / (frozen_params + trainable_params), 4),
        "loss_before": round(loss_before, 4),
        "loss_after": round(loss_after, 4),
    }


def bbox_iou(a: list[int], b: list[int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return round(inter / max(area_a + area_b - inter, 1e-9), 4)


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    sr, wav_samples = load_voice_wav()
    frames, det_events = load_video_keyframes()
    eval_data = load_caption_asr_eval()
    layout = load_layout_cells()

    with measure_latency("ch04_multimodal_guard") as timer:
        barge_in = vad_barge_in_fsm(sr, wav_samples)
        vid_merge = video_token_merge(frames, det_events)
        rf = rectified_flow_demo()
        lora = projector_lora_step()
        iou = bbox_iou(layout["ground_truth_bbox_p01_gauge"], layout["predicted_bbox_p01_gauge"])

        gt_objs = set(eval_data["scene_objects_gt"])
        pred_objs = set(eval_data["caption_objects_pred"])
        hallucinated = sorted(pred_objs - gt_objs)
        chair_i = round(len(hallucinated) / max(len(pred_objs), 1), 4)
        conflict = eval_data["ocr_text_value"] != eval_data["vlm_caption_value"]

    result = {
        "duplex_barge_in": barge_in,
        "video_token_merge": vid_merge,
        "rectified_flow": rf,
        "projector_lora": lora,
        "grounding_iou": iou,
        "hallucination_guard": {
            "chair_i": chair_i,
            "hallucinated_objects": hallucinated,
            "ocr_value": eval_data["ocr_text_value"],
            "vlm_value": eval_data["vlm_caption_value"],
            "modality_conflict_detected": conflict,
            "guardrail_action": "abstain_or_flag" if conflict or chair_i > 0.2 else "allow",
        },
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch04_multimodal_guard.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch04_expert", run_expert())
