# Deterministic data QA

T03는 T01 manifest와 원본 TAR를 다시 검증하고, 원문을 출력에 복제하지 않은 채 텍스트와
오디오 QA 지표 및 수동 청취 큐를 만듭니다. 자동 지표는 파일을 삭제하지 않으며 모든 metrics와
queue record의 `auto_drop_eligible`은 `false`입니다.

## 지표 계약

각 ASR source는 다음 구조를 가집니다.

- `family`, 정규화 문자 수, 정답 대비 문자 수 차이와 basis points
- 2자 이상이면서 10% 이상 부족한 shortfall gate
- 숫자 유무 불일치
- sequence alignment의 matched/coverage, strict prefix/suffix match, aligned
  prefix/suffix omission 문자 수

`consensus`는 shortfall, prefix omission, suffix omission, 숫자 불일치마다 source count와
정렬된 source 목록을 기록합니다. shortfall과 boundary에는 서로 다른 ASR family가 두 개
이상인지도 기록합니다. ASR, alignment, consensus의 모든 내부 object는 schema에서 required
field와 `additionalProperties: false`로 닫혀 있습니다.

T03 입력은 T01의 `dataset_id`가 source summary와 모든 manifest record에서 같아야 하며,
ASR keyset은 `aws_transcribe`, `whisper_base`, `whisper_medium`, `whisper_large` 정확히
네 개여야 합니다. 빈 keyset, 임의 이름, 누락·추가 source, mixed dataset은 hard fail입니다.
TAR, manifest, summary는 처리 뒤와 최종 publish 직전에 byte size/SHA-256을 다시 확인합니다.

오디오 지표는 44.1 kHz 왼쪽 채널에서 다음을 계산합니다.

- 10 ms RMS frame, `-40 dBFS` 기준의 앞뒤 energy silence
- unweighted PCM RMS/peak proxy
- exact full-scale sample과 near-full-scale plateau
- 정규화 문자 수 대비 duration OLS와 scaled MAD 기반 robust z

현재 capability는 energy boundary와 RMS proxy만 `true`입니다. VAD와 forced alignment는
아직 구현되지 않았으므로 `false`이며 자동 drop 판단에 사용하지 않습니다.

## priority 1..4

| priority | 계약 |
|---|---|
| 1 | cross-family shortfall과 cross-family prefix/suffix omission이 함께 있음 |
| 2 | cross-family 단일 신호, ASR 2개 이상 shortfall, 같은-family boundary 3개 이상 합의, no-signal 또는 clipping plateau |
| 3 | 그 밖의 boundary 2개 합의, 숫자 불일치, 긴 경계 무음, duration/level 이상치 |
| 4 | 다른 이유가 없는 deterministic 1% clean audit sample |

등급 안에서는 `(가장 큰 consensus source 수, 전체 consensus 수, cross-family 신호 수,
shortfall source 수, 경계 무음, |duration z|, utterance_id)` 순으로 강한 증거를 먼저 둡니다.
따라서 3개 Whisper의 같은-family 합의가 2개 source의 약한 cross-family 단일 신호보다 뒤로
밀리지 않습니다. family 다양성은 consensus 강도가 같을 때만 tie-break로 사용합니다.

익명화된 참조 코퍼스 사례([`DATA_AUDIT.md`](DATA_AUDIT.md))에서 P1은 cross-family shortfall과
cross-family prefix omission이 동시에 겹치는 `utt_example_p1_a`, `utt_example_p1_b` 두 건입니다.
`utt_example_p2_a`는 같은-family 다중 Whisper 합의이므로 P2로 분류됩니다.

## 참조 코퍼스 QA 집계 요약 (익명화)

아래 수치는 3,922발화 참조 코퍼스에 strict nested schema와 strength-aware 정렬 계약을 적용해
실행한 집계 결과입니다.

| 항목 | 결과 |
|---|---:|
| metrics record 수 | 3,922 |
| review queue record 수 | 262 |
| priority 1 / 2 / 3 / 4 분포 | 2 / 7 / 215 / 38 |
| Whisper large gate 8% / 10% / strong | 12 / 9 / 2 |
| shortfall consensus 2+ / 3+ / 4 | 7 / 3 / 1 |
| 대표 7건 집합 | [`DATA_AUDIT.md`](DATA_AUDIT.md)의 익명화 7건 패턴과 일치 |
| long silence lead / trail / union | 34 / 18 / 51 |
| duration OLS intercept | -150.657837 ms |
| duration OLS slope | 190.319282 ms/char |
| duration scaled MAD | 402.195470 ms |
| `|z| > 3.5` | 31 (긴 쪽 28, 짧은 쪽 3) |
| `|z| > 5` | 1 |
| prefix consensus 2+ / cross-family | 7 / 4 |
| suffix consensus 2+ | 0 |
| shortfall ∩ boundary / cross-family both | 4 / 2 |
| 원문·전사·절대경로 노출 | 0 |
| `auto_drop_eligible=true` | 0 |

## 실행

```bash
uv run m1-voice-build-qa \
  --archive <archive.tar> \
  --source-manifest manifests/private/t01-source-manifest.jsonl \
  --source-summary manifests/private/t01-source-manifest.jsonl.meta.json \
  --metrics-output manifests/private/t03-qa-metrics.jsonl \
  --queue-output manifests/private/t03-review-queue.jsonl
```

개인 음성 없이 T03 다중 ASR 모의 QA와 priority 1..4 큐 생성을 바로 시험하려면 CC0 합성
오디오 기반 `m1-voice-run-demo`(`scripts/demo/run_synthetic_demo.py`)를 실행할 수 있습니다.

출력은 먼저 `0600` 임시 파일로 모두 staging하고 summary를 마지막 commit marker로
publish합니다. metrics와 queue를 publish한 뒤 각 byte size/SHA-256을 read-back 검증하고
summary를 마지막에 publish합니다. consumer는 summary가 존재하고 그 안의 두 hash가 실제
metrics/queue와 일치할 때만 완료된 실행으로 취급해야 합니다. 중간 실패 때 새 metrics/queue와
이전 summary가 함께 남을 수 있지만 hash 불일치로 incomplete run임을 판별할 수 있습니다.

metrics/queue/summary는 각각
[`t03-qa-metrics-v1.schema.json`](../schemas/t03-qa-metrics-v1.schema.json)과
[`t03-review-queue-v1.schema.json`](../schemas/t03-review-queue-v1.schema.json),
[`t03-qa-summary-v1.schema.json`](../schemas/t03-qa-summary-v1.schema.json)을 따릅니다.
runtime semantic validator는 source count/list/family, reasons, priority, queue evidence/membership/order,
summary aggregate/hash 및 `auto_drop=false`를 다시 계산합니다.
