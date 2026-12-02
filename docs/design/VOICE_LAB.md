# Voice Lab visual specification

ImageGen으로 만든 전체 화면 concept를 React 구현의 시각 기준으로 사용합니다.

- Desktop: [`voice-lab-desktop-concept.png`](voice-lab-desktop-concept.png), native 1600×1000
- Mobile: [`voice-lab-mobile-concept.png`](voice-lab-mobile-concept.png), native 852×1854

## Design system

- Background: true near-black `#10110f`; header `#0d0e0c`; rail/band `#171815`
- Text: warm off-white `#f3f1e8`; secondary `#a9aca3`; muted `#777b73`
- Signal accent: acid lime `#b8f55a`, active playback/focus/selection에만 사용
- Border: `rgba(243, 241, 232, 0.16)` hairline; gradient와 glow는 사용하지 않음
- Type: Korean-capable system sans for content, system monospace for IDs/time/config
- Spacing: 4, 8, 12, 16, 20, 24, 32, 48, 64px
- Radius: 8px controls, circular transport/account controls; panel/card shadow 없음
- Container: 72px header + up to 388px desktop rail + open main workspace

재사용 component family는 header, sample rail/list row, filter control, transport control,
waveform/seek, detail tabs, definition list입니다. 별도 card grid를 만들지 않습니다.

## Visible-copy lock

첫 화면에는 `VOICE LAB`, `내 목소리 TTS 평가`, `GitHub로 보호됨`, `샘플`,
`문장 또는 ID 검색`, `전체`, `한국어`, `English`, `비교 듣기`, `원본`, `Zero-shot`,
`Fine-tuned`, `세부 정보`, `평가 메모`, `모델`, `체크포인트`, `언어`, `CER`,
`WER`, `화자 유사도`, `생성 설정`만 사용합니다. 상태 영역에는 결과 수, public-safe fixture 여부,
동기화 상태만 표시합니다. private email, 경로, URL, object key는 표시하지 않습니다.

## Interaction and responsive behavior

- 한 번에 하나의 audio만 재생하며 play/pause, seek, elapsed/duration을 제공
- 선택 sample, language filter, detail tab, hover, keyboard focus를 구분
- 여러 실험 결과가 있을 때 rail의 모델·체크포인트 select로 비교 후보를 명시적으로 선택
- `null` metric은 `측정 전`으로 표시하고 0으로 바꾸지 않음
- 900px 이하에서는 sample rail을 modal drawer로 전환하고, 닫힌 drawer는 focus 순서에서
  제거하며 44px 이상 tap target을 유지
- audio 행은 mobile에서 label 위, transport/waveform/time 아래로 재배치
- loading, catalog error, empty search 결과도 같은 open-layout 규칙으로 표시
- 평가 메모는 서버에 전송하지 않고 현재 브라우저 세션의 App state에서 sample별로 유지

## Icon inventory

Menu, shield/check, search, play, pause, close만 사용합니다. 모두 1.75px outline 계열이며
play/pause만 활성 transport 원 안에서 fill 처리합니다. 외부 icon font는 사용하지 않습니다.
