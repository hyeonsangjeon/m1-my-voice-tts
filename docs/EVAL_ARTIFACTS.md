# T07 synthesis artifact contract

학습 전후 음성을 같은 플레이어와 평가 코드에서 비교하기 위한 공통 계약입니다. 합성 1건은
`t07-synthesis-artifact.v1` 레코드 1개이고, 플레이어 catalog는 레코드 배열을 감싼
`t07-player-catalog.v1` JSON 문서입니다.

## 핵심 원칙

- `artifact_id`, `object_id` 등은 prefix와 무작위 128-bit hex로 만든 opaque ID입니다.
- `sample_id`는 UI에 표시할 짧은 평가 ID이고 storage key나 원본 경로로 사용하지 않습니다.
- manifest에는 로컬 경로, Azure/R2 bucket key, URL, SAS, hostname, 자격 증명을 넣지 않습니다.
- `object_id`는 권한이 아닙니다. 플레이어는 인증된 same-origin API에 ID를 전달하고 API가
  서버 내부에서만 private R2 key로 변환합니다.
- 원본/reference 음성은 최대 60초·50 MiB, 합성 음성은 최대 300초·100 MiB입니다.
- `generated_audio`와 `reference.audio`는 평가에 사용한 canonical 파일입니다. WAV/PCM16과
  Ogg/Opus를 허용하며, metric은 이 canonical bytes의 SHA-256에 결합됩니다.
- `playback_audio`와 `reference.playback_audio`는 canonical 파일에서 만든 브라우저용
  mono Ogg/Opus 48 kHz 파생본입니다. 플레이어와 private R2에는 이 파일만 게시합니다.
- 각 playback record의 `source_audio_sha256`는 대응 canonical SHA-256과 같아야 하고 decoded
  duration 차이는 100ms 이하여야 합니다. 생성 결과 bytes/hash는 reference와 같을 수 없습니다.
- `duration_ms`는 decoded `frame_count`와 `sample_rate_hz`에서 반올림한 값과 일치해야 합니다.
- CER/WER는 삽입 오류 때문에 1을 넘을 수 있습니다. 미산출 값은 0이 아니라 `null`입니다.
- 한국어 레코드의 WER, 영어 레코드의 CER은 v1에서 `null`로 고정합니다.
- target `language`와 `reference.language`는 다를 수 있습니다. 영어 cross-lingual 합성에서도
  화자 conditioning reference는 한국어 녹음을 그대로 사용할 수 있습니다.
- `speaker_similarity`는 raw cosine 범위 `[-1, 1]`이며 미산출 값은 `null`입니다.
- `metric_profile_sha256`는 전사 정규화·ASR·speaker encoder 설정을 포함한 immutable 평가
  profile의 digest입니다. 같은 평가 문장을 비교하는 후보는 동일 profile ID와 digest를 씁니다.

레코드 스키마는
[`t07-synthesis-artifact-v1.schema.json`](../schemas/t07-synthesis-artifact-v1.schema.json),
catalog manifest 스키마는
[`t07-player-catalog-v1.schema.json`](../schemas/t07-player-catalog-v1.schema.json),
공개 안전 fixture는
[`t07-player-catalog.public.json`](../fixtures/public/t07-player-catalog.public.json)에 있습니다.
fixture의 문장과 object ID는 UI 개발용이고 실제 음성이나 개인 데이터와 무관합니다.

## 검증

```bash
uv sync --frozen --extra contracts
uv run python -m unittest tests.test_t07_schema_contract
npm --prefix apps/player run validate:catalog -- ../../fixtures/public/t07-player-catalog.public.json
```

JSON Schema는 단일 record의 구조 제약입니다. frame/duration 산술, canonical/playback
source digest와 길이 허용 오차, evaluation/model별 후보 완결성 같은 cross-record 의미 제약은
`validate:catalog` CLI까지 통과해야 게시할 수 있습니다.

파인튜닝 전 baseline 검수 단계에서는 evaluation group에 zero-shot artifact만 있어도 게시할 수
있습니다. fine-tuned artifact가 추가된 뒤에는 같은 model의 zero-shot artifact가 반드시 함께
있어야 합니다.

실제 catalog와 음성 object는 Git에 넣지 않습니다. 배포 단계에서는 두 단계 검증에 더해 실제
object의 SHA-256, byte size, codec/container, decoded frame count를 다시 확인하고, 같은
`evaluation_item_id` 안의 text/reference/metric profile 일관성과 candidate 중복도 검사해야 합니다.
