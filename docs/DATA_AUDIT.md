# Data audit: reference corpus methodology

이 문서는 원본 TAR 아카이브를 디스크에 추출하지 않고 스트리밍으로 검사한 방법론과,
외부 정답/ASR CSV 결과를 `file_name`으로 결합해 얻은 익명화된 참조 코퍼스 집계 결과를
기록합니다. 개인 음성 아카이브 없이도 `m1-voice-run-demo`(`scripts/demo/run_synthetic_demo.py`)로
CC0 합성 오디오 기반 전체 감사·QA 파이프라인을 바로 실행해 볼 수 있습니다.

## 무결성과 포맷

참조 코퍼스(단일 화자 3,922발화) 스트리밍 감사 요약:

- WAV: 3,922개
- `<metadata.csv>`와 basename 기준 1:1 완전 일치
- 누락, 추가, 중복, 손상 WAV: 0개
- 모든 WAV: 44.1 kHz, stereo, PCM16
- 모든 WAV의 좌우 채널은 전체 샘플 단위로 동일한 dual-mono
- 첫 채널 전체에서 full-scale sample(`+32767`, `-32768`) 없음
- mono 변환은 한 채널을 선택하는 방식으로 무손실 수행 가능

## 길이 분포

| 지표 | 값 |
|---|---:|
| 총 길이 | 17,422.84초 / 4시간 50분 22.84초 |
| 평균 | 4.442초 |
| 중앙값 | 4.10초 |
| 최소 / 최대 | 1.32초 / 12.88초 |
| p05 / p95 | 2.361초 / 8.00초 |
| p99 | 9.516초 |
| 2초 미만 | 62개 |
| 8초 초과 | 196개 |
| 10초 초과 | 24개 |

## 정답과 식별자

정답 기준표는 `<metadata.csv>` 형식을 따릅니다.

- 조인 키: `file_name`
- 정답: `ground_truth`
- `word_lenth`: 오디오 길이가 아니라 raw `ground_truth`의 문자 수(legacy 컬럼명 유지)
- `word_lenth == len(ground_truth)`: 3,922/3,922

문자 수 비교에는 raw `word_lenth` 대신 아래 정규화 결과를 사용합니다.

```text
NFKC → casefold → 공백·문장부호 제거 → 문자/숫자 유지
```

```text
G = len(normalize(ground_truth))
H = len(normalize(transcribe_sentence))
delta = G - H
shortfall = delta / G
```

## 1차 문자 수 필터

Whisper large 단독 기준:

- 민감한 검토 큐: `delta >= 2` and `shortfall >= 8%` → 12개
- 기본 우선 검토: `delta >= 2` and `shortfall >= 10%` → 9개
- 강한 이상치: `delta >= 3` and `shortfall >= 15%` → 2개

4개 ASR(AWS, Whisper base/medium/large)의 10% shortfall consensus:

- 2개 이상: 7개
- 3개 이상: 3개
- 4개 모두: 1개

AWS는 단독 shortfall 후보가 많아 AWS 결과만으로 파일을 제외하지 않습니다.

### 10% shortfall이 2개 모델 이상인 대표 사례 (익명화)

아래 표는 실제 비공개 발화 파일명과 원문을 제거하고 실패 패턴별로 익명화한 사례입니다.

| 익명 예시 ID | 판정 및 실패 패턴 |
|---|---|
| `utt_example_p1_a` | 모든 ASR이 문장 시작 어절을 누락한 cross-family prefix omission P1 후보 |
| `utt_example_p2_a` | 같은-family 다중 Whisper가 문장 시작 어절을 누락한 same-family prefix omission P2 후보 |
| `utt_example_num_a` | 한글 수사 표기와 아라비아 숫자 표기 간 길이 차이로 발생한 numeric normalization exception, 잘림 후보에서 제외 |
| `utt_example_label_a` | 실제 발화와 정답 라벨 불일치 가능성 (label mismatch) |
| `utt_example_family_a` | Whisper 계열만 문장 앞부분을 누락하고 AWS는 전체 인식한 same-family prefix omission |
| `utt_example_p1_b` | 서로 다른 ASR 계열(AWS/Whisper base)의 cross-family prefix omission과 shortfall이 겹치는 P1 후보 |
| `utt_example_family_b` | AWS/Whisper base에서만 prefix omission이 발생하고 Whisper medium/large는 전체 인식한 경계 후보 |

새 명시적 boundary 정책은 aligned omission 2자 이상을 source별 신호로 보고 합의를
계산합니다. prefix consensus 2개 이상은 7개, 그중 cross-family는 4개입니다. suffix
consensus 2개 이상은 0개입니다. 10% shortfall과 boundary consensus가 겹치는 파일은 4개,
shortfall과 boundary가 모두 cross-family인 P1은 2개입니다.

## 경계 무음

다음 수치는 10ms RMS frame과 `-40 dBFS`를 사용한 휴리스틱이며 실제 VAD가 아닙니다.

| 지표 | 앞 | 뒤 |
|---|---:|---:|
| 중앙값 | 10ms | 30ms |
| p95 | 50ms | 60ms |
| p99 | 210ms | 80ms |
| 최대 | 950ms | 1,830ms |
| 250ms 초과 | 34개 | 18개 |

양쪽 중복 1개를 제외하면 `>250ms` trim 검토 대상은 51개입니다. 반대로 대부분의 파일은
경계 여유가 매우 짧아서 단순히 “첫/마지막 50ms에 에너지가 있다”는 이유로 잘림 판정을
내리면 과다 검출됩니다.

## 길이와 문자 수의 관계

정규화 문자 수는 8–59자, 중앙값은 22자입니다.

```text
예상 길이(ms) = -150.657837 + 190.319282 × 정규화 문자 수
residual scaled MAD = 402.195470ms
```

- `|z| > 3.5`: 31개(긴 쪽 28, 짧은 쪽 3)
- `|z| > 5`: 1개
- 짧은 쪽 3개는 Whisper CER 0이므로 잘림보다 빠른 낭독일 가능성이 큼

회귀 이상치는 자동 제외가 아니라 청취 순서 결정에만 사용합니다. trim 후보를 먼저 처리한 뒤
duration regression을 다시 계산해야 합니다.

## 최종 QA 판정

각 파일은 다음 중 하나로 분류합니다.

- `keep`: 음성과 정답이 일치하고 경계가 온전함
- `correct_text`: 음성은 온전하지만 실제 발화가 정답과 다름
- `retrim`: 불필요한 앞뒤 패딩만 제거하면 살릴 수 있음
- `drop`: 음소 중간이 잘렸거나 복구 불가능한 음질 문제

현재 T03는 `auto_drop=false`이며 아래 세 신호를 이용한 자동 block은 구현하지 않습니다.
향후 사람이 확인한 정책을 도입하려면 다음 조건이 함께 있어야 합니다.

1. 문자 수 shortfall gate 통과
2. 서로 다른 계열 ASR 2개 이상이 같은 시작/끝 구간 누락
3. forced alignment와 VAD도 해당 경계 음소 부재를 지지

전체 단어가 빠졌지만 남은 발화가 깨끗하면 실제 발화에 맞게 정답을 수정해 살릴 수 있습니다.
파일이 음소 중간에서 시작하거나 끝나면 drop합니다.
