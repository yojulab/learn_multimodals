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
./run.sh exec app python -m shared.lecture_data
./run.sh exec app pytest -v
```

로컬 실행 (`PYTHONPATH` 불필요):
```bash
/tmp/lecture_venv/bin/python -m shared.lecture_data
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch03_modern_clip_vlm_colpali_rag/02_expert.py
/tmp/lecture_venv/bin/pytest chapters -v
```

## 데이터셋 구조 (`data/`)

| 경로 | 용도 | Git 추적 |
| :--- | :--- | :--- |
| `data/vision_docs/gauge_and_chart_table.png` | 게이지·막대차트·표 복합 이미지 | 추적 |
| `data/vision_docs/doc_layout_cells.json` | 표 셀 좌표·OCR 스트림·IoU 박스 | 추적 |
| `data/audio/factory_voice_command.wav` | 16kHz 모노 PCM 음성 명령 + Barge-in 구간 | 추적 |
| `data/video_eval/work_video_keyframes.npz` | 12프레임 비디오 패치 시퀀스 & 검출 이벤트 | 추적 |
| `data/video_eval/caption_asr_eval.json` | ASR WER/CER, CHAIR 환각, 모달리티 충돌 평가셋 | 추적 |
| `data/outputs/` | 챕터 실행 산출물 (`ch01_mfcc_fusion.json`, `ch02_gen_metrics.json`, `ch03_anyres_colpali.png`, `ch04_multimodal_guard.json`) | `.gitignore` |

## 실습 트랙 비교

| 트랙 | 파일 | 목적 | 특징 |
| :--- | :--- | :--- | :--- |
| 입문자용 (Beginner) | `01_beginner.py` | 핵심 수식/알고리즘 최소 구현 | `sys.path` 부트스트랩 포함, 직접 실행 가능 |
| 실무형 (Expert) | `02_expert.py` | 프로덕션 검증·지표 분석 | 디스크 미디어 로드 및 `data/outputs/` 저장 |
| 최소 노트북 | `lab_minimal.ipynb` | 비교 실행 노트북 | nbformat v4, 3~4셀 |
| 자동 검증 | `test_chXX.py` | 불변량 테스트 | `pytest` 오프라인 실행 |

## Lecture Chapters (`chapters/ch01~ch04`)

| 챕터 | 디렉터리 | 핵심 주제 | 산출물 |
| :--- | :--- | :--- | :--- |
| **Ch01** | `chapters/ch01_classic_late_fusion_ocr_mfcc/` | Late Fusion & CCA, CNN-RNN 캡셔닝/초기 VQA, OCR 구조 손실, 실제 `.wav` STFT/MFCC, 반이중 지연시간 | `data/outputs/ch01_mfcc_fusion.json` |
| **Ch02** | `chapters/ch02_classic_keyframe_vae_gan_metrics/` | 키프레임 중복 분석, VAE/KL, GAN 모드 붕괴, GPU 학습 비용 계산기, CIDEr-TFIDF & WER/CER | `data/outputs/ch02_gen_metrics.json` |
| **Ch03** | `chapters/ch03_modern_clip_vlm_colpali_rag/` | Cross-Attention, CLIP/SigLIP, AnyRes 동적 타일링 & MLP 프로젝터, ColPali `MaxSim` RAG & PIL 그리드 | `data/outputs/ch03_anyres_colpali.png` |
| **Ch04** | `chapters/ch04_modern_duplex_voice_videollm_flow_guard/` | 실음성 `.wav` VAD & Barge-in FSM, Video-LLM 토큰 병합, Rectified Flow, LoRA & CHAIR/IoU 가드레일 | `data/outputs/ch04_multimodal_guard.json` |
