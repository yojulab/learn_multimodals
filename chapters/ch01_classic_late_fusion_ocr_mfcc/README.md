# Ch01. Late Fusion, SVD 기반 CCA, OCR 직렬화 손실, STFT/MFCC와 반이중 지연시간

## 1. 단원 학습 목표 & 아키텍처 위치
- 독립 비전/텍스트 예측기의 **Late Fusion (Soft Voting)**과 **SVD 기반 CCA (Canonical Correlation Analysis)** 투영을 구현합니다.
- 단순 OCR 텍스트 직렬화가 차트/표의 2D 행·열 좌표를 잃어버리는 한계를 정량 시연합니다.
- 오디오 파형에 대한 **STFT 스펙트로그램**과 **Mel-Filterbank → Log → DCT (MFCC)** 특징 추출을 직접 구현합니다.
- **반이중(`STT -> LLM -> TTS`)** 순차 파이프라인의 누적 지연시간을 계산합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    V[Vision Features] --> LF[Late Fusion Soft Voting]
    T[Text Features] --> LF
    V --> CCA[SVD-Based CCA Projection]
    T --> CCA
    A[Audio Waveform] --> STFT[STFT -> Mel Filterbank -> MFCC]
    STFT --> HD[Half-Duplex: STT -> LLM -> TTS Latency]
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: Late Fusion 소프트 보팅 & 반이중 지연시간 계산 최소 구현
- `02_expert.py`: SVD CCA, OCR 표 구조 손실 진단, STFT/Mel-Filterbank/MFCC 추출 (`run_expert()`)
- `lab_minimal.ipynb`: 실행 및 지표 비교 노트북
- `test_ch01.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh exec app python3 chapters/ch01_classic_late_fusion_ocr_mfcc/02_expert.py
  ./dockers/run.sh exec app pytest chapters/ch01_classic_late_fusion_ocr_mfcc -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch01_classic_late_fusion_ocr_mfcc/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch01_classic_late_fusion_ocr_mfcc/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"Mel-Filterbank의 필터 개수(n_mels=26 vs 40)를 바꿀 때 MFCC 주파수 분해능 차이를 설명해줘."`
  2. `"Late Fusion 가중치 w를 그리드 서치로 최적화해 정확도가 최대가 되는 조합을 찾아줘."`
  3. `"반이중 지연시간(STT+LLM+TTS)을 스트리밍 파이프라인과 비교하는 표를 만들어줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] SVD CCA의 정규 상관 계수가 `[0.0, 1.0]` 범위이며 합성 상관 데이터에서 높게 측정되는가?
- [ ] 단순 OCR 직렬화 후 표 열-값 정렬 관계 손실이 감지되는가?
- [ ] MFCC 출력 텐서에 `NaN`/`Inf`가 없고 기대 shape `(n_frames, n_mfcc)`를 만족하는가?
- [ ] 실무 팁: 반이중 음성 파이프라인은 각 단계 지연이 직렬 합산되어 체감 응답 속도가 급격히 저하됩니다.
