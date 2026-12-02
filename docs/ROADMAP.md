# Roadmap

## 1. 데이터 인벤토리와 QA

- [x] T01: 아카이브 WAV와 metadata/ASR CSV를 `file_name`으로 1:1 결정적 검증
- [x] T02: verified dual-mono 왼쪽 채널로 44.1/24/16 kHz PCM16 mono 파생본 생성
- [x] T03: 정답/ASR shortfall, prefix/suffix, duration, 경계 무음, RMS/clipping 지표 생성
- [x] T03: `auto_drop=false` 수동 검토 큐와 strength-aware priority 1..4 계약
- [ ] VAD와 forced alignment를 추가하고 사람이 `keep/correct_text/retrim/drop` 판정

## 2. Zero-shot 기준선 및 Apple Silicon 로컬 프리셋

- Qwen3-TTS Base
- VoxCPM2
- Chatterbox Multilingual 또는 Confucius4-TTS
- 동일한 reference와 한국어/영어 평가 문장으로 비교
- [x] Qwen3-TTS zero-shot용 private config·immutable resume·재현성 검증 runner 추가
- [x] Apple Silicon(M1) 로컬 `mlx-audio` Qwen3-TTS 0.6B/1.7B preset 및 offline/live 분리 CLI 추가
- [x] Qwen3-TTS Base seed/temperature/reference 비교 매트릭스 평가 파이프라인 검증
- [ ] 다국어(한국어/영어) 진단 배치 구조화 평가 및 후속 비교 매트릭스 확장

## 3. Azure 학습

- Qwen3-TTS 0.6B 소규모 SFT로 데이터·평가 파이프라인 검증
- Qwen3-TTS 1.7B Base SFT
- VoxCPM2 LoRA 비교 실험
- 체크포인트별 한국어 CER, 영어 WER, 화자 유사도, 누락/반복, 사람 청취 평가

## 4. 배포 판단

- 한국어는 fine-tuned checkpoint를 우선 사용
- 영어 품질이 저하되면 multilingual base의 zero-shot 경로와 언어별 라우팅
- 모델/가중치 라이선스를 다시 확인한 뒤 배포 범위 결정

## 5. 비공개 평가 플레이어

- T07 synthesis artifact schema와 public-safe fixture로 학습/평가/player 계약 통일
- reference, zero-shot, fine-tuned 비교 재생과 한국어/영어 filter 제공
- Cloudflare Access GitHub 단일 계정 + Worker JWT 이중 검증
- private R2 Opus streaming, strict opaque ID mapping, single Range 지원
- [x] 좋음/보류/제외, 네 가지 1–5점, 언어별 문제 태그, 선택 메모를 R2에 저장
- [x] 다음 catalog 교체용 exact `evaluation_item_id` 교집합 strict dry-run/migration artifact 생성기 추가
- [ ] 실제 교체 전 remote audio 존재·hash 검증, Worker-enforced exclusive evaluation drain,
  destination-absent CAS, notes-first/catalog-last 인증 one-shot adapter와 운영 rehearsal 완료
- [x] private R2 catalog 게시 및 Cloudflare Access 단일 소유자 보호 구성 문서화
- [ ] 필요할 때만 별도 custom domain을 연결하고 같은 Access 정책을 재검증

## 6. 오픈소스 준비 및 재현성 (OSS Readiness)

- [x] 개인 음성·원문 없이 5분 내 T01→T02→T03→T07 전체 흐름을 검증하는 CC0 합성 데모(`m1-voice-run-demo`) 제공
- [x] 저장소 아티팩트 가드(`.mp4`/`.mov` 포함) 강화 및 프라이버시·PII 감사 완료
- [ ] 외부 공개 게이트 승인 후 1-commit allowlist squash 공개 릴리스
