# Deterministic audio derivatives

T02는 검증된 T01 manifest와 summary를 원본 TAR와 다시 대조한 뒤, 각 dual-mono WAV의
왼쪽 채널을 선택해 모델별 mono PCM16 WAV를 만듭니다. 원본 TAR를 디스크에 추출하거나
수정하지 않습니다.

## 입력 계약

- T01 manifest와 summary는 `schema_version`, `dataset_id`, `record_count`, manifest
  byte size/SHA-256이 일치해야 합니다.
- 로컬 raw TAR는 Git ignore 상태를 유지하고 mode `0600`으로 제한합니다.
- summary의 원본 TAR byte size/SHA-256은 실제 TAR와 일치해야 합니다.
- manifest는 `file_name` ASCII 순으로 정렬되어야 하며 중복이 없어야 합니다.
- TAR는 manifest와 `file_name` keyset이 정확히 같아야 합니다.
- 각 TAR member는 regular file, 안전한 단일 basename, 32 MiB 이하이어야 합니다.
- 각 WAV byte size/SHA-256/frame count는 T01과 일치해야 합니다.
- 각 WAV는 stereo PCM16 44.1 kHz이고 모든 sample에서 좌우 채널이 같아야 합니다.

입력 검증이나 처리 중 재검증이 실패하면 기존 immutable run은 바뀌지 않습니다. 오류에는
논리적 source와 고정 code, `file_name`만 포함하며 private 경로와 원문은 포함하지 않습니다.

## 출력 profile

| profile | 형식 | consumer |
|---|---|---|
| `pcm16_mono_44100` | WAV, PCM16, mono, 44.1 kHz | canonical 보존본 |
| `pcm16_mono_24000` | WAV, PCM16, mono, 24 kHz | Qwen3-TTS 12Hz, CosyVoice3 |
| `pcm16_mono_16000` | WAV, PCM16, mono, 16 kHz | VoxCPM2 audio encoder |

44.1 kHz는 검증된 dual-mono의 왼쪽 sample을 그대로 보존합니다. 24/16 kHz는 ffmpeg swr의
고정 filter size, phase shift, interpolation, dither 설정으로 만듭니다. 두 resample
profile은 WAV 하나당 ffmpeg 프로세스 한 개에서 함께 생성하므로 3,922개 입력에 7,844개
프로세스를 만들지 않습니다.

## 결정성과 publish

`derivation_id`는 다음 canonical JSON의 SHA-256으로 결정합니다.

1. T01 manifest SHA-256
2. 원본 TAR SHA-256
3. channel/codec/container/resampler recipe
4. ffmpeg 첫 version line, 전체 version 출력 SHA-256, 실행 binary SHA-256
5. `t02-audio-builder.v2` contract, Python implementation/version
6. seekable stdlib `wave` PCM16 mono writer contract와 고정 PCM/WAV probe SHA-256

출력은 `data/private/t02-audio/<derivation_id>/` 아래에 있습니다. 같은 identity의 run은
덮어쓰지 않습니다. 새 run 전체를 `0700` staging directory에 만들고 모든 WAV/manifest를
`0600`으로 기록·검증한 뒤 directory rename 한 번으로 publish합니다. 동시 실행이 먼저 같은
run을 publish하면 승자의 manifest, keyset, profile totals, 모든 WAV hash/format/mode를 다시
검증해 같은 결과로 수렴합니다.

existing run 검증은 summary, source, recipe, profile totals, record, derivative의 정확한 keyset을
강제합니다. manifest가 선언한 파일과 필요한 parent directory를 계산한 뒤 run 전체를
non-following traversal로 열거하므로 추가 파일/directory, symlink, FIFO 같은 비정상 entry,
잘못된 `0600`/`0700` mode도 거부합니다. 이 검증에는 runtime `jsonschema` dependency를
사용하지 않습니다.

각 JSONL 행은
[`t02-audio-derivatives-v1.schema.json`](../schemas/t02-audio-derivatives-v1.schema.json),
summary는
[`t02-audio-derivatives-summary-v1.schema.json`](../schemas/t02-audio-derivatives-summary-v1.schema.json)
계약을 따릅니다. 절대경로, 원문, ASR 전사는 기록하지 않습니다.

## 실행

```bash
uv run m1-voice-build-derivatives \
  --archive <archive.tar> \
  --source-manifest manifests/private/t01-source-manifest.jsonl \
  --source-summary manifests/private/t01-source-manifest.jsonl.meta.json \
  --output-root data/private/t02-audio
```

개인 음성 아카이브 없이 파생 생성과 검증 흐름을 시험하려면 CC0 합성 오디오 기반
`m1-voice-run-demo`(`scripts/demo/run_synthetic_demo.py`)를 실행하면 됩니다.

같은 명령을 다시 실행하면 오디오를 재생성하지 않고 immutable run 전체를 검증합니다.
다른 ffmpeg binary/build, Python implementation/version 또는 WAV writer probe 결과는 다른
`derivation_id`를 만듭니다.

재생성 없이 현재 identity의 run 존재와 exact inventory만 검증하려면 같은 명령에
`--verify-only`를 추가합니다. 현재 identity의 directory가 없으면 새 run을 만들지 않고
`EXISTING_RUN_MISSING`으로 실패합니다.

## Fingerprint serialization

profile inventory SHA-256 입력은 `file_name` ASCII 순 record마다 다음 네 field를 UTF-8로
직렬화해 연결합니다. field separator는 단일 NUL byte(`00`), record terminator는 LF
byte(`0a`)이며 마지막 record에도 LF가 있습니다.

```text
relative_path NUL sha256 NUL byte_size_decimal NUL frame_count_decimal LF
```

계약 이름은
`relative_path_nul_sha256_nul_byte_size_nul_frame_count_lf.v1`이며 builder identity에도
포함됩니다.

idempotency state SHA-256은 run root `.`과 모든 descendant를 relative POSIX path
오름차순으로 정렬한 뒤 다음 여섯 field를 같은 NUL/LF 규칙으로 직렬화합니다.

```text
relative_path NUL kind NUL mode_4digit_octal NUL inode_decimal NUL size_decimal NUL mtime_ns_decimal LF
```

`kind`는 `directory`, `file`, `symlink`, `other` 중 하나입니다. 계약 이름은
`relative_path_nul_kind_nul_mode_octal_nul_inode_nul_size_nul_mtime_ns_lf.v1`입니다.
inode/mtime을 포함하므로 이 값은 machine 간 artifact identity가 아니라 같은 로컬 run의
무수정 재실행 증명에만 사용합니다.

## 참조 코퍼스 실행 검증 요약 (익명화)

단일 화자 참조 코퍼스(3,922발화)로 `t02-audio-builder.v2` 계약을 전수 실행하고
manifest/schema, 모든 WAV hash/format/duration, 파일·디렉터리 권한을 검증했습니다.

| 항목 | 결과 |
|---|---:|
| 입력 발화 수 | 3,922 |
| 출력 파생 WAV 수 (3 profiles) | 11,766 |
| 전체 출력 파일 수 (WAV + manifest + summary) | 11,768 |
| 총 길이 (세 profile 동일) | 17,422.84초 |
| 파일 / directory mode | `0600` / `0700` |
| profile 간 최대 duration 차이 | 0 μs |
| strict existing-run 재실행 검증 | state hash 전후 동일 확인 |

`derivation_id`에는 Python patch version과 로컬 `ffmpeg` binary fingerprint가 포함됩니다.
기존 immutable run을 identity로 다시 찾거나 `--verify-only`로 검증할 때는 생성 당시와
동일한 Python/ffmpeg 런타임을 사용해야 하며, 다른 런타임 버전은 동일한 입력이라도 별도
immutable `derivation_id`를 의도적으로 생성합니다.
