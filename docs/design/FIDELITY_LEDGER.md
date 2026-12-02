# Voice Lab fidelity ledger

Desktop concept 1600×1000, logical mobile 430×932, ImageGen mobile native raster
852×1854를 기준으로 비교했습니다.

| Comparison point | Concept evidence | Browser evidence | Resolution |
| --- | --- | --- | --- |
| Container geometry | 388px 안팎 left rail, open main workspace | 첫 구현 rail 340px | `clamp(..., 388px)`로 맞춤 |
| Transport alignment | label x≈426, control x≈580 | 수정 후 x≈423, x≈573 | desktop grid label column을 150px로 조정 |
| Waveform motif | row 대부분을 채우는 조밀한 bars | 첫 구현은 약 절반 길이 | bar density를 76→126으로 늘림 |
| Active state | lime button, waveform, playhead, focus ring | browser 재생 시 동일 state와 `aria-label` pause 확인 | 일치 |
| Color/material | true near-black, warm white, acid lime, hairlines, no gradient | CSS token `#10110f`, `#f3f1e8`, `#b8f55a`와 1px rules | 일치 |
| Icon fidelity | menu, shield/check, search, play, pause outline family | mobile shield 첫 구현은 solid silhouette | 실제 shield/check SVG를 mobile에도 재사용 |
| Responsive structure | sample rail becomes drawer, audio rows stack | 430×932에서 drawer/scrim, 44px+ controls, stacked rows 확인 | 닫힌 drawer `inert`, open 시 close focus, 닫을 때 menu focus 복귀까지 확인 |
| Mobile raster scale | generated concept는 requested logical size의 약 2× raster | 430×932 logical과 852×1854 native 둘 다 확인 | 실제 device usability를 위해 logical viewport의 readable type/tap size를 우선; native raster에서는 layout continuity 확인 |
| Candidate cardinality | concept는 한 baseline/fine-tune pair를 전제로 함 | 실제 catalog는 모델·체크포인트가 여러 개일 수 있음 | rail에 compact model/checkpoint select를 추가; open-layout과 시각 token은 유지 |

최종 desktop은 1600×1000, mobile은 430×932로 다시 캡처했습니다. 두 화면 모두 console
warning/error 0건이며, 첫 화면·재생·sample 변경 시 정지·영어 filter·drawer focus/stacking을
실제 브라우저에서 확인했습니다.
