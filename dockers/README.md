# `learn_multimodals` Docker 빠른 시작 가이드

## 1. 실습 컨테이너 기동
```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app python -m shared.lecture_data
./run.sh exec app pytest -v
```

## 2. 데이터셋 및 산출물
- 커밋된 오프라인 미디어: `data/vision_docs/`, `data/audio/`, `data/video_eval/`
- 실행 산출물(Git 무시): `data/outputs/` (`ch01_mfcc_fusion.json`, `ch02_gen_metrics.json`, `ch03_anyres_colpali.png`, `ch04_multimodal_guard.json`)

## 3. 트러블슈팅
- `.env.docker` 누락 시 `dockers/.env.docker` 파일을 확인하세요.
- `chmod +x dockers/run.sh`로 실행 권한을 부여하세요.
- 각 챕터 스크립트에 `_REPO_ROOT` `sys.path` 부트스트랩이 포함되어 있어 `env -u PYTHONPATH` 상태에서도 실행됩니다.
