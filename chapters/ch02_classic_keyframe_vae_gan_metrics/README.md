# Ch02. 균등 키프레임 중복, VAE 재매개변수화, GAN 모드 붕괴와 캡셔닝/음성 평가 지표

## 1. 단원 학습 목표 & 아키텍처 위치
- 균등 FPS(Uniform Sampling) 키프레임 추출이 정적 구간에서 만드는 프레임 중복률(Redundancy)을 정량 측정합니다.
- **VAE 재매개변수화 트릭**($z = \mu + \sigma \odot \epsilon$)과 **KL Divergence** 손실, **GAN 모드 붕괴(Mode Collapse) 다양성 지표**를 구현합니다.
- 캡셔닝 **n-gram Precision(BLEU-like)**과 Levenshtein DP 기반 **WER(Word Error Rate) / CER(Character Error Rate)** 평가기를 직접 구현합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    V[Synthetic Video Frames] --> KF[Uniform FPS Redundancy Check]
    L[Latent mu, logvar] --> VAE[VAE Reparam + KL Divergence]
    G[Generated Samples] --> GAN[GAN Mode-Collapse Diversity]
    C[Hypothesis / Reference] --> MET[n-gram Precision + DP WER/CER]
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: VAE 재매개변수화 트릭 및 KL 발산 최소 구현 (`run_beginner()`)
- `02_expert.py`: 키프레임 중복 분석, GAN 다양성 지표, n-gram 지표, Levenshtein DP WER/CER (`run_expert()`)
- `lab_minimal.ipynb`: 실행 및 지표 비교 노트북
- `test_ch02.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh exec app python3 chapters/ch02_classic_keyframe_vae_gan_metrics/02_expert.py
  ./dockers/run.sh exec app pytest chapters/ch02_classic_keyframe_vae_gan_metrics -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch02_classic_keyframe_vae_gan_metrics/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch02_classic_keyframe_vae_gan_metrics/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"균등 FPS 대신 프레임 차분(MAD) 임계값 기반 적응형 키프레임 샘플러를 추가해줘."`
  2. `"KL Annealing 스케줄러(beta-VAE)가 KL 항에 미치는 영향을 시뮬레이션해줘."`
  3. `"WER 계산 시 대소문자·구두점 정규화가 점수에 주는 변화를 테스트해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] `mu=0, logvar=0`일 때 KL Divergence가 `0.0`인가?
- [ ] 모드 붕괴 샘플의 다양성 점수가 정상 다양 샘플보다 현저히 낮은가?
- [ ] 동일 문자열의 WER/CER이 `0.0`이며 편집 거리 DP가 정확한가?
- [ ] 실무 팁: 균등 FPS 추출은 VLM 토큰 예산을 낭비하므로 Ch04의 이벤트 기반/토큰 병합 전략과 비교하세요.
