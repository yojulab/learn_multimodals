# `learn_multimodals` Docker 빠른 시작 가이드

## 1. 실습 컨테이너 기동
```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app pytest -v
```

## 2. 트러블슈팅
- `.env.docker` 누락 시 `dockers/.env.docker` 파일을 확인하세요.
- `chmod +x dockers/run.sh`로 실행 권한을 부여하세요.
- 모든 실습은 `LECTURE_OFFLINE_FALLBACK=true` 기반으로 GPU/외부 API 없이 실행됩니다.
