# `learn_multimodals` — Part 3-3. 멀티모달 AI 실습 저장소

GPU나 유료 API 키, 대용량 모델 다운로드 없이 **NumPy / SciPy / Pillow / Pydantic** 기반으로 100% 오프라인 실행되는 멀티모달 AI 커리큘럼입니다. Classic(Late Fusion, CCA, OCR 직렬화 한계, STFT/MFCC, VAE/GAN, WER/CER)에서 Modern(CLIP/SigLIP, AnyRes VLM 프로젝터, ColPali MaxSim 멀티벡터 RAG, Full-Duplex 음성 Barge-in, Video-LLM 토큰 병합, Rectified Flow, CHAIR/IoU 가드레일)까지 다룹니다.

## 아키텍처 개요

```mermaid
flowchart LR
    A[Ch01: Late Fusion / CCA / OCR / MFCC] --> B[Ch02: Keyframe / VAE / GAN / WER-CER]
    B --> C[Ch03: CLIP & SigLIP / AnyRes VLM / ColPali MaxSim]
    C --> D[Ch04: Duplex VAD / Video-LLM / Flow / Hallucination Guard]
```

## Docker 3단계 빠른 시작

```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app pytest -v
```

로컬 실행:
```bash
PYTHONPATH=. /tmp/lecture_venv/bin/pytest chapters -v
```

## 실습 트랙 비교

| 트랙 | 파일 | 목적 | 특징 |
| :--- | :--- | :--- | :--- |
| 입문자용 (Beginner) | `01_beginner.py` | 핵심 수식/알고리즘 최소 구현 | ~40~70줄, `run_beginner() -> dict` |
| 실무형 (Expert) | `02_expert.py` | 프로덕션 검증·지표 분석 | Pydantic/dataclass 검증, `run_expert() -> dict` |
| 최소 노트북 | `lab_minimal.ipynb` | 비교 실행 노트북 | nbformat v4, 3~4셀 |
| 자동 검증 | `test_chXX.py` | 불변량 테스트 | `pytest` 오프라인 실행 |

## Lecture Chapters (`chapters/ch01~ch04`)

| 챕터 | 디렉터리 | 핵심 주제 |
| :--- | :--- | :--- |
| **Ch01** | `chapters/ch01_classic_late_fusion_ocr_mfcc/` | Late Fusion 소프트 보팅 & SVD CCA, OCR 직렬화 구조 손실, STFT/Mel-Filterbank/MFCC, 반이중 지연시간 |
| **Ch02** | `chapters/ch02_classic_keyframe_vae_gan_metrics/` | 균등 FPS 키프레임 중복 분석, VAE 재매개변수화 & KL 발산, GAN 모드 붕괴 다양성, n-gram & WER/CER |
| **Ch03** | `chapters/ch03_modern_clip_vlm_colpali_rag/` | CLIP InfoNCE vs SigLIP Sigmoid 손실, AnyRes 동적 타일링 & MLP 프로젝터, ColPali MaxSim 멀티벡터 RAG |
| **Ch04** | `chapters/ch04_modern_duplex_voice_videollm_flow_guard/` | 에너지/ZCR VAD & Barge-in 상태머신, Video-LLM 시공간 토큰 병합, Rectified Flow, LoRA & CHAIR/IoU 가드레일 |
