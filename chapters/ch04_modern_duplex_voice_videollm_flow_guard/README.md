# Ch04. 전이중 VAD Barge-in, Video-LLM 토큰 병합, Rectified Flow & 환각 가드레일

## 1. 단원 학습 목표 & 아키텍처 위치
- 에너지/ZCR(Zero-Crossing Rate) 기반 **VAD(Voice Activity Detection)**와 TTS 재생 중 사용자 발화를 감지해 즉시 중단하는 **Full-Duplex Barge-in 상태머신**을 구현합니다.
- **Video-LLM 시공간 토큰 병합(Spatio-Temporal Token Merging)**과 검출기 이벤트 하이브리드 요약을 다룹니다.
- 직선 경로 **Rectified Flow Matching** 합성 생성기와 **VLM Projector LoRA 파라미터 효율** 계산을 수행합니다.
- **CHAIR(객체 환각 지표)**, **Bounding Box Grounding IoU**, **텍스트-이미지 모달리티 충돌 가드레일**을 통합 검증합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    AUD[Audio Stream] --> VAD[Energy/ZCR VAD] --> BI[Full-Duplex Barge-In FSM]
    VID[Video Tokens] --> TM[Spatio-Temporal Token Merging]
    NOISE[Noise x0] --> RF[Rectified Flow Matching]
    OUT[VLM Output + BBox] --> GUARD[CHAIR / IoU / Modality Conflict Guard]
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: 에너지 VAD & Barge-in 상태머신 최소 구현 (`run_beginner()`)
- `02_expert.py`: VAD+ZCR Barge-in, 토큰 병합, Rectified Flow, LoRA 계산, CHAIR/IoU/모달리티 충돌 가드레일
- `lab_minimal.ipynb`: 실행 및 가드레일 검증 노트북
- `test_ch04.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh exec app python3 chapters/ch04_modern_duplex_voice_videollm_flow_guard/02_expert.py
  ./dockers/run.sh exec app pytest chapters/ch04_modern_duplex_voice_videollm_flow_guard -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch04_modern_duplex_voice_videollm_flow_guard/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch04_modern_duplex_voice_videollm_flow_guard/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"VAD Barge-in에서 오탐(기침/잡음)을 줄이기 위한 최소 연속 프레임(hangover) 카운터를 추가해줘."`
  2. `"Rectified Flow Euler 스텝 수(n_steps=4, 10, 40)에 따른 종점 오차 수렴을 비교해줘."`
  3. `"CHAIR_i와 CHAIR_s 지표가 높을 때 재생성을 트리거하는 가드레일 정책을 작성해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] TTS 재생 중 사용자 발화 프레임이 들어오면 상태가 `INTERRUPTED`로 전환되는가?
- [ ] Video-LLM 토큰 병합 후 토큰 수가 압축되어 연산량이 절감되는가?
- [ ] Rectified Flow 적분 결과가 타깃 분포 중심으로 수렴하며 CHAIR/IoU 가드레일이 동작하는가?
- [ ] 실무 팁: 멀티모달 에이전트 배포 전에는 반드시 **텍스트-이미지 충돌 탐지 및 Grounding IoU 회귀 테스트**를 CI에 포함하세요.
