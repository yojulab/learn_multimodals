# Ch03. CLIP InfoNCE vs SigLIP, AnyRes 동적 타일링 VLM & ColPali MaxSim 멀티모달 RAG

## 1. 단원 학습 목표 & 아키텍처 위치
- 공유 임베딩 공간에서 **CLIP Symmetric Cross-Entropy (InfoNCE)** 손실과 **SigLIP Sigmoid Pairwise** 손실을 비교하고 제로샷 매칭을 수행합니다.
- 고해상도 이미지를 종횡비에 맞춰 분할하는 **AnyRes 동적 타일링**과 **Vision-to-LLM MLP 프로젝터**를 구현합니다.
- 단순 OCR RAG와 **ColPali 스타일 비전 패치 멀티벡터 Late-Interaction (`MaxSim`)** 멀티모달 RAG의 표/차트 검색 정확도를 비교합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    IMG[High-Res Chart/Table Image] --> AR[AnyRes Dynamic Tiling]
    AR --> PROJ[Vision-to-LLM MLP Projector]
    PROJ --> MP[Multi-Vector Patch Embeddings]
    Q[Query Token Embeddings] --> MS[ColPali MaxSim Late Interaction]
    MP --> MS
    Q --> CLIP[CLIP InfoNCE vs SigLIP Loss]
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: CLIP InfoNCE 대칭 손실 & 제로샷 매칭 최소 구현
- `02_expert.py`: CLIP vs SigLIP 손실, AnyRes 타일링 + MLP 프로젝터, OCR RAG vs ColPali MaxSim 비교
- `lab_minimal.ipynb`: 실행 및 손실/검색 비교 노트북
- `test_ch03.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh exec app python3 chapters/ch03_modern_clip_vlm_colpali_rag/02_expert.py
  ./dockers/run.sh exec app pytest chapters/ch03_modern_clip_vlm_colpali_rag -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch03_modern_clip_vlm_colpali_rag/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch03_modern_clip_vlm_colpali_rag/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"CLIP의 temperature(logit_scale)를 1.0, 5.0, 14.0으로 바꿀 때 InfoNCE 손실과 엔트로피 변화를 비교해줘."`
  2. `"AnyRes 타일 수(max_tiles=4 vs 6)에 따른 VLM 비전 토큰 예산 트레이드오프를 계산해줘."`
  3. `"ColPali MaxSim 연산을 배치 행렬곱으로 최적화하고 메모리 사용량을 추정해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] 정렬된(aligned) 쌍의 CLIP InfoNCE/SigLIP 손실이 뒤섞인(misaligned) 쌍보다 낮은가?
- [ ] Pillow로 생성한 합성 고해상도 이미지가 AnyRes 그리드로 정확히 타일링되는가?
- [ ] ColPali `MaxSim` 검색이 정답 차트/표 페이지를 Top-1으로 회수하는가?
- [ ] 실무 팁: 복잡한 PDF 표·차트 문서에서는 OCR 파이프라인 대신 비전 패치 기반 Late-Interaction(ColPali)이 강건합니다.
