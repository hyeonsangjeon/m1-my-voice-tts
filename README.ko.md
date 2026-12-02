# m1-my-voice-tts

[English](README.md) | [한국어](README.ko.md)

원본 음성을 Git에 올리지 않고 한국어·영어 cross-lingual TTS 데이터 정제, 다중 ASR 합의 QA, 청취 평가 플레이어, Apple Silicon `MLX-Audio` 로컬 추론 프리셋을 한 흐름으로 검증하는 오픈소스 파이프라인입니다.

단일 화자 음성 데이터는 생체 정보 위험이 크고, 앞뒤가 잘린 발화·잘못된 정답 라벨·리샘플링 오디오와 평가 manifest 불일치가 조용히 섞이면 TTS 학습 품질이 무너집니다. 이 저장소는 공개 파이프라인 코드·JSON 스키마·fail-closed 프라이버시 가드를 Git에 두고, 원본 음성·비공개 manifest·모델 가중치는 로컬과 비공개 스토리지에 격리합니다. 개인 음성이나 클라우드 계정 없이도 5분 안에 CC0 합성 데모를 끝까지 돌려볼 수 있습니다.

```text
  원본 TAR + 정답 CSV + 4종 ASR CSV (비공개 아카이브 또는 CC0 합성 fixture)
       │
       ▼
  [T01] Ingest Manifest ────────► TAR 미추출 메모리 헤더 검사, PCM16·SHA-256 검증
       │
       ▼
  [T02] Audio Derivation ───────► 결정적 44.1 / 24 / 16 kHz mono WAV 생성 (--verify-only)
       │
       ▼
  [T03] Multi-ASR Consensus QA ─► 4종 ASR shortfall·경계 합의 + 오디오 지표 → P1–P4 큐 (auto_drop=false)
       │
       ▼
  [MLX-Audio / Matrix Runner] ──► Apple Silicon Qwen3-TTS 0.6B·1.7B 프리셋 + immutable zero-shot 실행기
       │
       ▼
  [T07] Voice Lab Player ───────► 원본 vs Zero-shot vs Fine-tuned 청취 UI (로컬 / Cloudflare Access+R2)
       │
  [CI Guard] scripts/ci/guard-repository.sh — 오디오·비디오·아카이브·가중치·시크릿·비공개 스키마 차단
```

## 아키텍처와 파이프라인 단계

| 단계 | 실행 진입점 | 역할 | 출력 계약 |
| --- | --- | --- | --- |
| **T01 Ingest** | `m1-voice-build-manifest` (`scripts/data/build_ingest_manifest.py`) | TAR를 디스크에 풀지 않고 WAV 헤더를 검사하며 정답·4종 ASR CSV(`aws_transcribe`, `whisper_{base,medium,large}`)를 `file_name`으로 결합 | `t01-source-manifest.v1` JSONL + `.meta.json` |
| **T02 결정적 파생** | `m1-voice-build-derivatives` (`scripts/data/build_audio_derivatives.py`) | 검증된 dual-mono 왼쪽 채널로 44.1 / 24 / 16 kHz mono PCM16 WAV 생성 (`ffmpeg`·Python 지문 포함) | `t02-audio-derivatives.v1` + `--verify-only` 재검증 |
| **T03 다중 ASR 합의 QA** | `m1-voice-build-qa` (`scripts/data/build_qa_manifest.py`) | 2개 ASR 계열·4개 모델의 문자 부족률(shortfall), 앞뒤 누락 합의, `-40 dBFS` 경계 무음, RMS/clipping, 길이 z-score 계산 | `t03-qa-metrics.v1` + P1–P4 `t03-review-queue.v1` (`auto_drop_eligible=false`) |
| **T07 Voice Lab 플레이어** | `apps/player` (`npm --prefix apps/player run dev`) | React 19 + Vite A/B 청취 평가 UI(1–5점 평가, 언어별 문제 태그) 및 선택적 비공개 Cloudflare Worker + Access + R2 배포 | `t07-player-catalog.v1`, `t07-synthesis-artifact.v1`, `t07-evaluation-notes.v2` |
| **Apple Silicon MLX-Audio 및 Zero-Shot 실행기** | `m1-voice-mlx-preset` (`scripts/inference/run_mlx_audio_preset.py`), `scripts/experiments/run_qwen_zero_shot_matrix.py` | 체크인된 Qwen3-TTS 0.6B/1.7B 로컬 프리셋(`presets/mlx_audio/`)과 오프라인 HF 환경을 강제하는 재시작 가능 실험 매트릭스 실행기 | `mlx-audio-preset-v1.schema.json`, `qwen-zero-shot-matrix-config-v1.schema.json` |
| **저장소 프라이버시 가드** | `bash scripts/ci/guard-repository.sh` | 오디오, 비디오(`.mp4`/`.mov`), TAR 아카이브, 모델 가중치, 시크릿, 50 MiB 초과 파일, 비공개 스키마, 미승인 T07 fixture를 fail-closed 차단 | 통과 `0` / 차단 `1` |

### 이 저장소가 검증하는 것과 증명하지 않는 것

- **오프라인 CI에서 검증됨 (계정 없음, 개인 음성 없음)**: 결정적 T01/T02/T03 파이프라인 동작, `ffmpeg` 44.1/24/16 kHz 파생과 `--verify-only` 수렴, `auto_drop_eligible=false` 기반 4종 ASR 합의 큐 정렬, T07 JSON Schema와 cross-record 의미 검증, Voice Lab UI 및 Cloudflare Worker 인증·R2 단위 테스트, `MLX-Audio` 프리셋 스키마·plan·offline-mock 검증, 저장소 아티팩트 가드 규칙.
- **오프라인 테스트와 합성 fixture가 증명하지 않는 것**: 실제 Qwen3-TTS나 VoxCPM2 가중치의 음성 자연스러움(MOS), 화자 유사도, 한국어 CER, 영어 WER, Apple Silicon 추론 속도(RTF/지연 시간). 이 수치들은 CI에서 **측정하지 않으며**, 사용자가 로컬 모델 가중치로 직접 추론·평가하기 전까지 `null`로 남습니다.
- **QA 신호 범위**: 현재 T03는 에너지 기반 경계 무음(`-40 dBFS`)과 unweighted PCM RMS/clipping만 활성화되어 있습니다. 신경망 VAD와 forced alignment는 아직 구현 전이므로 모든 레코드의 `auto_drop_eligible`은 `false`로 고정합니다.

## 5분 재현 데모 (개인 음성 없음, CC0 합성 Fixture)

클라우드 계정, Hugging Face 모델 다운로드, 개인 음성 파일 없이 로컬에서 바로 끝낼 수 있는 경로입니다.

### 사전 준비

- [`uv`](https://docs.astral.sh/uv/) (`uv.lock` 기준 Python 3.11 자동 고정)
- `PATH`에 설치된 `ffmpeg`
- Node.js 24+ 및 `npm` (선택 사항, Voice Lab 플레이어 UI 실행용)

### 1. 합성 데이터·파생·QA 파이프라인 End-to-End 실행

```bash
uv sync --python 3.11 --frozen --extra contracts
uv run --python 3.11 --frozen --extra contracts m1-voice-run-demo --output-dir "$(mktemp -d)"
```

직접 스크립트 경로로 실행하려면 `uv run --python 3.11 --frozen --extra contracts python scripts/demo/run_synthetic_demo.py --output-dir "$(mktemp -d)"`를 사용합니다.

Git 밖의 격리된 임시 디렉터리 안에서 다음 단계를 순서대로 검증합니다.

1. [`fixtures/public/synthetic-demo-corpus.public.json`](fixtures/public/synthetic-demo-corpus.public.json)을 바탕으로 `ffmpeg`가 CC0 dual-mono 44.1 kHz PCM16 WAV, `synthetic-cc0.tar`, 4종 mock ASR CSV를 합성합니다.
2. **T01** ingest를 실행해 `t01-source-manifest.jsonl`을 만들고 [`schemas/t01-source-manifest-v1.schema.json`](schemas/t01-source-manifest-v1.schema.json)으로 검증합니다.
3. **T02** 파생으로 `44.1 kHz`, `24 kHz`, `16 kHz` mono WAV를 만든 뒤 `--verify-only`로 불변 수렴을 확인합니다.
4. **T03** 다중 ASR 합의 QA를 실행해 `auto_drop_eligible=false`가 유지된 P1/P2/P3 청취 우선순위 큐를 생성합니다.

### 2. 로컬 Voice Lab 청취 평가 플레이어 실행

```bash
npm --prefix apps/player ci && npm --prefix apps/player run dev
```

브라우저에서 `http://127.0.0.1:4173`을 엽니다. 로컬 개발 모드는 공개 안전 fixture([`fixtures/public/t07-player-catalog.public.json`](fixtures/public/t07-player-catalog.public.json))와 브라우저 합성 톤만 사용하므로 실제 음성, 이메일, Cloudflare Access 토큰이 필요하지 않습니다.

### 5분 데모의 증명 범위

- **증명함**: 현재 머신에서의 결정적 TAR ingest, 다중 샘플레이트 `ffmpeg` 파생과 멱등성 검증, 4종 ASR 합의 우선순위 분류, JSON Schema 계약 검증, Voice Lab UI 동작.
- **증명하지 않음**: 실제 TTS 음성 복제 품질, 한·영 발음 자연스러움, 화자 유사도, CER/WER, Apple Silicon 추론 속도(오디오는 `ffmpeg`·브라우저 합성 톤이며 ASR 입력은 mock 전사임).

## Apple Silicon `MLX-Audio` 로컬 추론 프리셋

`presets/mlx_audio/` 아래 프리셋은 가중치나 개인 프롬프트를 Git에 넣지 않고 Apple Silicon 로컬 Qwen3-TTS 설정을 고정합니다.

- [`presets/mlx_audio/qwen3-tts-0.6b-m1-local.json`](presets/mlx_audio/qwen3-tts-0.6b-m1-local.json) — 16 GB+ Apple Silicon 로컬 기준선 (24 kHz, `ko`/`en`, `repetition_penalty=1.5`)
- [`presets/mlx_audio/qwen3-tts-1.7b-m1-local.json`](presets/mlx_audio/qwen3-tts-1.7b-m1-local.json) — 24 GB+ Apple Silicon 고용량 프리셋 (24 kHz, `ko`/`en`, `repetition_penalty=1.5`)

실행 CLI는 `m1-voice-mlx-preset`([`scripts/inference/run_mlx_audio_preset.py`](scripts/inference/run_mlx_audio_preset.py))이며 [`schemas/mlx-audio-preset-v1.schema.json`](schemas/mlx-audio-preset-v1.schema.json)으로 검증합니다.

### 결정적 오프라인 검증 (실제 가중치 불필요)

```bash
# 체크인된 프리셋과 하드웨어 요구 사항 목록 확인
uv run --python 3.11 --frozen --extra contracts m1-voice-mlx-preset --list-presets

# 가중치를 로드하지 않고 프리셋 스키마·런타임·생성 계획 검증
uv run --python 3.11 --frozen --extra contracts m1-voice-mlx-preset --preset qwen3-tts-0.6b-m1-local --plan-only

# --offline-mock 및 --live 전체 옵션 확인
uv run --python 3.11 --frozen --extra contracts m1-voice-mlx-preset --help
```

`--offline-mock`은 실제 가중치 없이 요청·receipt 계약을 검증하고 합성 톤 WAV와 함께 `execution_mode="offline_mock_no_live_weights"`, 모든 품질·지연 지표가 `null`인 JSON receipt를 생성합니다.

### 실제 로컬 가중치 실행 (사용자 로컬 스냅샷 필요)

Apple Silicon에서 실제 음성을 합성하려면 다음 절차를 따릅니다.

1. 로컬 Apple Silicon 환경에 `mlx-audio==0.5.1`을 설치하고 Qwen3-TTS Hugging Face 스냅샷을 Git 제외 경로에 내려받습니다.
2. `m1-voice-mlx-preset --preset qwen3-tts-0.6b-m1-local --live`(또는 `qwen3-tts-1.7b-m1-local`)에 로컬 `--model-snapshot`과 24 kHz mono PCM16 `--ref-audio`를 지정합니다.
3. 실행 시 `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `TRANSFORMERS_OFFLINE=1`을 강제해 외부 텔레메트리 없이 로컬 가중치만 읽으며, `mlx-audio`나 스냅샷이 없으면 네트워크 호출 전에 fail-closed로 중단합니다.

CI에서 실제 가중치를 실행하지 않으므로 MOS, RTF, CER, WER 수치는 기재하지 않습니다. 세부 프리셋 계약은 [`docs/MLX_AUDIO_PRESET.md`](docs/MLX_AUDIO_PRESET.md), 재시작 가능한 다중 시드 실험 매트릭스 실행기(`scripts/experiments/run_qwen_zero_shot_matrix.py`)는 [`docs/QWEN_ZERO_SHOT.md`](docs/QWEN_ZERO_SHOT.md)를 참고합니다.

## 로컬 청취 평가 플레이어 (Voice Lab)

![Voice Lab desktop concept](docs/design/voice-lab-desktop-concept.png)

`apps/player`는 파인튜닝 전후 체크포인트를 한 화면에서 대조하는 청취 평가 도구입니다.

- **A/B 비교 재생**: 평가 문장마다 **원본(Reference)**, **Zero-shot**, **Fine-tuned** 트랙을 나란히 두고 한국어·영어 필터(`전체`, `한국어`, `English`)와 단일 활성 오디오 재생·탐색을 제공합니다.
- **구조화 평가 (`v2`)**: 1차 판정, 네 가지 1–5점 척도, 언어별 문제 태그, 선택 메모를 기록합니다. 미측정(`null`) CER·WER·화자 유사도는 `0`으로 바꾸지 않고 `측정 전`으로 표시합니다.
- **선택적 비공개 Cloudflare 배포**: 단일 Cloudflare Worker + Static Assets(`run_worker_first=true`), Cloudflare Access(GitHub OAuth 단일 소유자 이메일 정책) + Worker JWT 이중 검증, 비공개 R2 버킷(`obj_*` opaque ID, `Cache-Control: private, no-store`, 단일 바이트 Range, ETag 조건부 `PUT /api/notes`)으로 운영합니다. 자세한 설정은 [`docs/CLOUDFLARE_PLAYER.md`](docs/CLOUDFLARE_PLAYER.md)와 [`apps/player/README.md`](apps/player/README.md)에 정리되어 있습니다.

## 한·영 Cross-Lingual 비교 오디오 안내

개인 음성 녹음은 이 저장소의 Git 이력에 일절 포함하지 않습니다. `scripts/ci/guard-repository.sh`가 추적 파일의 모든 오디오·비디오 바이너리를 차단합니다.

15초 한·영 음성 복제 비교 샘플도 Git 트리에 넣지 않습니다. 향후 Apple Silicon에서 실제 `MLX-Audio` 가중치를 **비개인(non-personal)** 참조 음성(예: CC0 퍼블릭 도메인 화자, 명시적 공개 동의를 받은 비개인 음성, 또는 합성 기준선)으로 로컬 실행한 뒤, 선택적으로 `.ogg`/`.opus`/`.wav` 비교 클립을 **GitHub Release** 자산으로 첨부하고 프리셋·모델 리비전·참조 음성 라이선스와 함께 연결할 수 있습니다.

## 프라이버시 경계와 주요 실패 경로

| 데이터 등급 | 저장 위치 | 포함 항목 |
| --- | --- | --- |
| **비공개 (Git 제외)** | 로컬 `0700`/`0600` 경로 또는 비공개 R2/Azure 스토리지 | 원본 WAV/TAR 아카이브, 파생 오디오, `.mp4`/`.mov`, 비공개 T01/T02/T03/T07/Qwen manifest, 평가 메모, 체크포인트, `.env`/`.dev.vars` |
| **공개 안전 fixture (Git 포함)** | `fixtures/public/`, `presets/mlx_audio/`, `schemas/` | CC0 합성 데모 명세, SHA-256 고정 T07 UI 카탈로그 fixture, MLX-Audio 프리셋, JSON 스키마 |
| **집계·계약 문서 (Git 포함)** | `docs/` | 스키마 계약, 비식별화된 기준 코퍼스 통계, 운영 가이드 |

### 흔한 실패 경로와 진단

- **`bash scripts/ci/guard-repository.sh`가 종료 코드 `1` 반환**: 차단된 파일 경로와 규칙(`forbidden artifact extension`, `private schema record`, `unapproved public T07 fixture content`, `>50 MiB`)을 출력합니다. 커밋 전에 해당 파일을 추적 해제하거나 제거합니다.
- **`ffmpeg` 누락**: `m1-voice-run-demo`와 `M1_REQUIRE_FFMPEG_TESTS=1` 테스트는 파생 전 `ffmpeg` 존재를 확인하고 중단합니다. `ffmpeg` 설치 후 재실행합니다.
- **호스트 Python 버전 불일치**: 기본 `python3`가 3.11이 아니면 `uv sync`와 `uv run`에 `--python 3.11`을 명시합니다.
- **`--live` 모드에서 `mlx-audio` 또는 스냅샷 누락**: 네트워크 요청 전에 fail-closed로 중단하고 설치·스냅샷 준비 안내를 출력합니다. 가중치 없이 검증할 때는 `--plan-only`나 `--offline-mock`을 사용합니다.
- **Cloudflare Worker 배포에서 HTTP `401`**: Cloudflare Access JWT 헤더나 Worker secret(`TEAM_DOMAIN`, `POLICY_AUD`, `ALLOWED_EMAIL`)이 없거나 불일치할 때 의도된 fail-closed 응답입니다.

## 한국어 음성 생태계 (관련 프로젝트)

같은 한국어 음성 처리·평가 흐름과 연결되는 공개 저장소입니다.

- [`hyeonsangjeon/computing-Korean-STT-error-rates`](https://github.com/hyeonsangjeon/computing-Korean-STT-error-rates) — 한국어 STT의 CER, WER, CRR, 키워드·개체명(NER)·정규화 평가를 제공하는 Python 패키지 (MIT, ★73).
- [`hyeonsangjeon/job-transcribe`](https://github.com/hyeonsangjeon/job-transcribe) — 한국어 ASR/STT 다중 엔진 벤치마크 분석 저장소. Whisper 및 AWS Transcribe CSV 포맷이 이 저장소의 T01/T03 ingest·합의 QA 입력 형식과 호환됩니다.

## 문서 안내

| 문서 | 내용 |
| --- | --- |
| [`docs/DATA_INGEST.md`](docs/DATA_INGEST.md) | T01 결정적 source manifest 계약 |
| [`docs/DATA_DERIVATION.md`](docs/DATA_DERIVATION.md) | T02 결정적 44.1 / 24 / 16 kHz mono 파생 및 `--verify-only` |
| [`docs/DATA_QA.md`](docs/DATA_QA.md) | T03 다중 ASR 합의 QA 지표 및 P1–P4 청취 큐 (`auto_drop=false`) |
| [`docs/DATA_AUDIT.md`](docs/DATA_AUDIT.md) | 비식별화 기준 코퍼스 감사와 수동 QA 판정 기준 (`keep`/`correct_text`/`retrim`/`drop`) |
| [`docs/MLX_AUDIO_PRESET.md`](docs/MLX_AUDIO_PRESET.md) | Apple Silicon `MLX-Audio` 로컬 프리셋 (오프라인 검증 vs. 실제 실행) |
| [`docs/QWEN_ZERO_SHOT.md`](docs/QWEN_ZERO_SHOT.md) | 재시작 가능한 immutable Qwen3-TTS zero-shot 매트릭스 실행기 |
| [`docs/EVAL_ARTIFACTS.md`](docs/EVAL_ARTIFACTS.md) | T07 합성 아티팩트 스키마와 플레이어 카탈로그 검증 |
| [`docs/CLOUDFLARE_PLAYER.md`](docs/CLOUDFLARE_PLAYER.md) | 비공개 Cloudflare Worker + Access + R2 플레이어 배포 및 비용 가드레일 |
| [`docs/MODEL_RESEARCH.md`](docs/MODEL_RESEARCH.md) | Cross-lingual TTS 모델 비교 및 선택 게이트 |
| [`docs/AZURE_GPU.md`](docs/AZURE_GPU.md) | 수동 `workflow_dispatch` Azure GPU 학습과 deallocate 가드레일 |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | 엔지니어링 마일스톤 |
| [`docs/design/VOICE_LAB.md`](docs/design/VOICE_LAB.md) | Voice Lab 시각·상호작용 명세 |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | 로컬 개발 환경, 검증 명령, 프라이버시 체크리스트 |
| [`SECURITY.md`](SECURITY.md) | 보안 취약점 제보 및 음성·생체 데이터 프라이버시 정책 |

## 검증 명령

```bash
# 저장소 아티팩트·프라이버시 가드
bash scripts/ci/guard-repository.sh

# Python 전체 단위·계약 테스트 (ffmpeg 필요)
M1_REQUIRE_FFMPEG_TESTS=1 uv run --python 3.11 --frozen --extra contracts python -m unittest discover -s tests -p 'test_*.py'

# Voice Lab 플레이어 및 Cloudflare Worker 검증
npm --prefix apps/player run typecheck
npm --prefix apps/player test
npm --prefix apps/player run validate:catalog -- ../../fixtures/public/t07-player-catalog.public.json
npm --prefix apps/player run build
(cd apps/player && npx wrangler deploy --dry-run --outdir "$(mktemp -d)")
```

## 라이선스

코드는 [MIT License](LICENSE)로 배포됩니다. 이 저장소는 음성 데이터셋이나 모델 가중치를 포함하지 않으며, 외부 TTS·ASR 모델과 사용자가 제공하는 음성은 각각의 라이선스 및 화자 동의 요건을 따릅니다.
