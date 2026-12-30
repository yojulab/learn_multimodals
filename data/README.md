# `data/` — `learn_multimodals` 오프라인 실습 데이터셋

모든 파일은 `python3 -m shared.lecture_data` 로 결정론적으로 생성/검증됩니다 (`seed=42`, 네트워크 불필요).

| 경로 | 용도 | Git 추적 |
| :--- | :--- | :--- |
| `vision_docs/gauge_and_chart_table.png` | 게이지·막대차트·표 복합 이미지 (ch03/ch04) | 추적 |
| `vision_docs/doc_layout_cells.json` | 표 셀 좌표·OCR 직렬화 스트림·IoU 박스 (ch01/ch03/ch04) | 추적 |
| `audio/factory_voice_command.wav` | 16kHz 모노 PCM 음성 명령 + Barge-in 구간 (ch01/ch04) | 추적 |
| `video_eval/work_video_keyframes.npz` | 12프레임 비디오 패치 시퀀스 & 검출 이벤트 (ch02/ch04) | 추적 |
| `video_eval/caption_asr_eval.json` | ASR WER/CER, CHAIR 환각, 모달리티 충돌 평가셋 (ch02/ch04) | 추적 |
| `outputs/` | 챕터 실행 산출물 (`ch01_mfcc_fusion.json` ~ `ch04_multimodal_guard.json`, `ch03_anyres_colpali.png`) | `.gitignore` |
