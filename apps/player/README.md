# Voice Lab player

학습 전후 reference, zero-shot, fine-tuned 음성을 한 화면에서 비교하는 React/Vite 앱과
Cloudflare Worker입니다. 개발 모드는 공개 fixture와 브라우저가 생성한 synthetic tone만
사용합니다. Production은 Cloudflare Access 인증 뒤 private R2 audio/catalog를 읽고 평가
판정, 항목별 점수, 문제 태그, 선택 메모를 현재 catalog ID별 R2 object에 저장합니다.

Node.js 24 이상을 사용합니다. catalog 게시 전에는 JSON Schema뿐 아니라 아래 semantic
validator도 반드시 실행합니다.

## Local development

```bash
npm ci
npm run dev
```

`http://127.0.0.1:4173`에서 열립니다. 실제 음성, email, Access token은 필요하지 않습니다.
개발 모드의 평가는 서버 저장 동작을 확인하기 위한 메모리 내 preview이며 페이지를 다시
불러오면 초기화됩니다. Mac 간 영속화는 인증된 Worker의 `/api/notes`에서만 동작합니다.
기존 `t07-evaluation-notes.v1` 메모는 읽을 때 그대로 보존되고 첫 평가 저장 시 v2 구조로
조건부 승격됩니다.

## Verification

```bash
npm run typecheck
npm test
npm run validate:catalog -- ../../fixtures/public/t07-player-catalog.public.json
npm run build
npx wrangler deploy --dry-run --outdir "$(mktemp -d)"
```

Production 설정과 비용·인증 guardrail은
[`docs/CLOUDFLARE_PLAYER.md`](../../docs/CLOUDFLARE_PLAYER.md)를 참고합니다.
