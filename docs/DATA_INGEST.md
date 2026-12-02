# Deterministic source manifest

T01은 원본 TAR를 디스크에 추출하지 않고 WAV member 하나씩 메모리에 버퍼링하며,
정답 CSV와 네 개 ASR CSV를 `file_name`으로 정확히 결합해 비공개 JSONL manifest를
만듭니다.

문장별 원천은 집계 JSON이 아니라 발화 단위 CSV입니다. 웹용 요약 JSON은 모델별 집계만
담고 있어 학습 데이터 조인에 사용하지 않습니다.

## 입력 계약

- 식별자: 소문자 32자리 hex와 `.wav` 확장자를 포함한 `file_name`
- 정답: `<metadata.csv>`의 `ground_truth`
- 정답 문자 수: legacy 컬럼 `word_lenth`; raw Python 문자 수와 정확히 같아야 함
- ASR: `transcribe_sentence`와 기존 `cer`
- WAV: 32 MiB 이하의 TAR regular PCM WAV member만 허용
- 선택적 고정 profile(`--profile`): 기대 발화 수, ASR 이름, 입력 SHA-256 fingerprint,
  샘플레이트·채널·bit depth·dual-mono 및 총 frame 불변조건을 자동 강제

빈 pandas index 컬럼과 `Unnamed: 0`은 허용하지만 사용하지 않습니다. 다른 알 수 없는
컬럼, 중복 ID, 누락·추가 ID, 정답 충돌, 길이 충돌, 빈 전사, 잘못된 CER, 안전하지 않은
TAR member, RIFF 크기 불일치, 뒤에 데이터가 붙은 WAV와 channel 불일치는 모두 hard
fail입니다. 입력은 parsing 뒤 다시 SHA-256을 계산해 실행 중 교체도 탐지합니다.

`utterance_id`는 `file_name[:-4]`로 만들며 legacy 코드의 `rstrip('.wav')`를 사용하지
않습니다. `rstrip`은 suffix가 아니라 문자 집합을 제거하므로 일부 식별자를 훼손합니다.

## 실행

출력 기본 위치는 Git에서 제외되는 `manifests/private/`입니다. CLI는 명시적인
`--allow-output-outside-private` 없이는 이 디렉터리 밖으로 쓰지 않습니다.

```bash
python3 scripts/data/build_ingest_manifest.py \
  --archive <archive.tar> \
  --metadata <metadata.csv> \
  --asr aws_transcribe=<asr_dir>/aws_transcribe.csv \
  --asr whisper_base=<asr_dir>/whisper_base.csv \
  --asr whisper_medium=<asr_dir>/whisper_medium.csv \
  --asr whisper_large=<asr_dir>/whisper_large.csv \
  --output manifests/private/t01-source-manifest.jsonl
```

개인 음성 아카이브 없이 T01→T02→T03→T07 전체 흐름을 바로 체험하려면 CC0 합성 오디오로
동작하는 zero-personal-voice 데모(`m1-voice-run-demo`, `scripts/demo/run_synthetic_demo.py`)를
사용할 수 있습니다.

manifest와 `t01-source-manifest.jsonl.meta.json`은 먼저 `0600` 임시 파일로 모두
기록됩니다. manifest를 publish한 다음 summary를 마지막 commit marker로 publish합니다.
downstream은 summary가 존재하고 그 안의 manifest SHA-256이 실제 파일과 일치할 때만
완료된 실행으로 취급합니다.

## 출력 계약

각 JSONL 행은 [JSON Schema](../schemas/t01-source-manifest-v1.schema.json)를 따릅니다.

- raw 정답과 ASR 문장은 trim, 숫자 변환 또는 Unicode 정규화 없이 보존
- dataset ID와 WAV byte size, SHA-256, sample rate, channel, sample width, frame count,
  dual-mono 여부 기록
- duration은 부동소수점으로 복제하지 않고 `frame_count / sample_rate_hz`로 계산
- 입력 순서와 무관하게 `file_name` ASCII 순으로 정렬
- UTF-8, compact sorted-key JSON, LF와 마지막 newline 사용
- 절대경로, 실행시각, hostname, argv, Azure URI 또는 SAS는 기록하지 않음

`legacy_cer`는 외부 ASR CSV에서 전달된 기존 산출값을 뜻합니다. 문자 shortfall, VAD, 경계
무음과 최종 `keep/correct_text/retrim/drop` 판정은 이 immutable source manifest를 입력으로
하는 T03 QA 단계에서 추가합니다.

## 참조 코퍼스 검증 요약 (익명화)

단일 화자 참조 코퍼스(3,922발화)를 고정 fingerprint로 두 번 반복 실행해 byte-identical
출력과 무결성을 확인했습니다.

| 항목 | 결과 |
|---|---:|
| record / unique `file_name` | 3,922 / 3,922 |
| 정답 raw 문자 수 일치 | 3,922 / 3,922 |
| 네 ASR source가 모두 있는 행 | 3,922 / 3,922 |
| audio format | 44.1 kHz, stereo, PCM16, dual-mono 3,922 / 3,922 |
| frame 기반 총 길이 | 17,422.84초 |
| 반복 실행 결정성 | 2회 실행 byte-identical 확인 |

두 실행 모두 절대경로 관련 key가 0개였고 manifest와 summary 권한은 `0600`이었습니다.

## 테스트

실제 원본이 없는 CI에서는 synthetic WAV/TAR/CSV fixture만 사용합니다.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py'
```

입력 검증 실패 시 기존 출력은 바뀌지 않습니다. publish 도중 summary 기록이 실패할 수
있으므로 summary를 commit marker로 보고 반드시 manifest hash를 확인해야 합니다. 오류
메시지는 고정 code와 logical source만 표시하며 private 경로와 문장 원문을 출력하지
않습니다.
