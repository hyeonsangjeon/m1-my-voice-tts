# Model research and experiment decision

조사 기준일: 2026-08-31

## 결정

1. **주 모델:** [Qwen3-TTS-12Hz-1.7B-Base](https://github.com/QwenLM/Qwen3-TTS)
2. **영어 보존 비교군:** [VoxCPM2](https://github.com/OpenBMB/VoxCPM) LoRA
3. **zero-shot 비교군:** [CosyVoice3 0.5B](https://github.com/QwenAudio/CosyVoice)
4. **빠른 실전 기준선:** [GPT-SoVITS v2Pro/ProPlus](https://github.com/RVC-Boss/GPT-SoVITS)

ChatGPT Pro에 동일한 데이터·언어·Azure 조건으로 별도 질의한 결과도 같은 Top 3와 Qwen3-TTS
1순위로 수렴했습니다.

## 후보 비교

| 모델 | 이 프로젝트에서의 역할 | 장점 | 주의점 | 라이선스 |
|---|---|---|---|---|
| Qwen3-TTS 12Hz 1.7B Base | 최종 SFT | 한국어·영어 포함 10개 언어, 공식 단일 화자 SFT, 단일 언어 화자 데이터의 다국어 전이 근거 | 공식 SFT는 full parameter training이며 peak VRAM 수치가 없음 | Apache-2.0 |
| VoxCPM2 | LoRA 비교군 | 30개 언어, 공식 LoRA/full FT, 영어 능력 보존 실험이 쉬움 | full FT보다 LoRA부터 검증해야 함 | Apache-2.0 |
| CosyVoice3 0.5B | zero-shot/학습 비교 | 한·영 cross-lingual, 공개 training stack | 개인 단일 화자 FT 경로가 앞의 둘보다 복잡 | Apache-2.0 |
| GPT-SoVITS v2Pro/ProPlus | 빠른 baseline | 전처리·ASR·학습 WebUI와 개인 음성 구축 경험이 풍부 | 최신 multilingual 모델보다 영어·자연스러움 상한이 낮을 수 있음 | MIT |
| Confucius4-TTS | watchlist | 최신 cross-lingual clone, 학습 코드 공개 | 2026-08 공개 직후라 운영 성숙도 부족 | Apache-2.0 |
| Chatterbox Multilingual v3 | zero-shot 참고 | 500M, 한·영, MPS 지원 | 공식 공개 FT recipe가 없음 | MIT |
| Fish Audio S2-Pro | 품질 참고 | 한·영 공개 성능이 강함 | 높은 VRAM과 Research License 제약 | 제한적 research license |

Qwen 기술 보고서와 공식 FT 자료:

- [Qwen3-TTS technical report](https://arxiv.org/html/2601.15621v1)
- [Qwen3-TTS fine-tuning guide](https://github.com/QwenLM/Qwen3-TTS/tree/main/finetuning)

VoxCPM 공식 FT 자료:

- [VoxCPM2 fine-tuning guide](https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html)

## 첫 번째 실험

학습 전에 동일한 조건으로 zero-shot blind bake-off를 수행합니다.

- 모델: Qwen3-TTS 1.7B Base, VoxCPM2, CosyVoice3
- reference: 정제된 10–15초 음성 3개
- 문장: 한국어 30개, 영어 30개
- 평가: 자연스러움, 화자 유사도, 한국어 CER, 영어 WER, 누락, 반복, 긴 무음

모델마다 reference와 평가 문장을 바꾸지 않습니다.

## Qwen 학습 계획

1. Qwen3-TTS 0.6B로 데이터 변환, codec 추출, checkpoint, 평가 파이프라인을 검증합니다.
2. 정제된 Gold 데이터만 사용해 1.7B Base single-speaker SFT를 실행합니다.
3. 모든 샘플에 같은 깨끗한 single-speaker reference를 사용합니다.
4. 별도 한국어·영어 validation을 추가하고 각 checkpoint에서 평가합니다.
5. 영어 품질이 base보다 나빠지기 시작하면 즉시 early stop합니다.

시작용 heuristic이며 공식 권장값으로 간주하지 않습니다.

- learning rate: `1e-6`–`2e-6`
- 1–3 epoch
- 0.25 epoch 간격 checkpoint
- 작은 batch + gradient accumulation/checkpointing

## 영어 보존 전략

한국어 SFT가 영어를 새로 가르치지는 않습니다. 영어 발음과 운율은 multilingual base의 능력을
보존해서 얻습니다.

- 낮은 learning rate와 짧은 학습
- checkpoint마다 고정 영어 WER/누락/반복 평가
- 합성 영어 데이터를 처음부터 학습에 섞지 않음
- Qwen SFT의 영어가 나빠지면 `ko -> fine-tuned`, `en -> base zero-shot`으로 라우팅
- VoxCPM2 LoRA on/off를 같은 영어 세트로 비교
- 본인의 실제 영어 억양까지 원하면 나중에 깨끗한 영어 30–60분을 추가 녹음

## Azure GPU 단계

Qwen 공식 FT 문서는 peak VRAM을 공개하지 않으므로 아래 값은 smoke/fit test로 확인할 계획값입니다.

| 단계 | VRAM | 작업 |
|---|---:|---|
| 1 | 24 GB | zero-shot, codec 추출, Qwen 0.6B smoke, Vox LoRA pilot |
| 2 | 48 GB | Qwen 1.7B batch 1 fit test, Vox full FT 최소 실험 |
| 3 | 80–96 GB | Qwen 1.7B full SFT, 배치·속도 여유 |

Azure 후보:

- [A100 80 GB: Standard_NC24ads_A100_v4](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nca100v4-series)
- [H100 NVL 94 GB: Standard_NC40ads_H100_v5](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ncadsh100v5-series)
- [RTX PRO 6000 Blackwell v6 24/48/96 GB](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nc-rtxpro6000-bse-v6-series?tabs=sizebasicgp,sizebasicco,sizebasicmo)

`Southeast Asia`에서 구독 quota와 실제 capacity를 먼저 확인합니다. A100 신규 capacity가 없으면
H100 또는 Blackwell v6로 전환합니다.

## 모델 선택 게이트

최종 선택은 공개 benchmark 순위가 아니라 이 데이터의 고정 평가셋으로 결정합니다.

- 한국어 합성 CER가 같은 test 실제 음성보다 1%p 이상 악화되지 않음
- 10% 이상 문자 shortfall 합성 결과가 1% 미만
- CER 15% 초과 catastrophic sample이 2% 미만
- 한국어·영어 누락/반복 없는 생성이 98% 이상
- base 대비 영어 WER와 화자 유사도 회귀가 허용 범위 이내
- 사람 blind 평가에서 자연스러움과 화자 유사도가 기준선보다 우수
