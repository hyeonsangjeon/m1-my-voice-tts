# Cloudflare private evaluation player

## Architecture

```text
Browser
  └─ Cloudflare Access: GitHub IdP + exact one-email policy
       └─ one Worker (every request validates Cf-Access-Jwt-Assertion)
            ├─ Static Assets binding: React player
            ├─ GET /api/catalog: sanitized catalog from private R2
            ├─ GET/PUT /api/notes: catalog-scoped structured evaluations in private R2
            └─ GET/HEAD /api/audio/:objectId: private R2, single Range support
```

Worker 하나가 authentication boundary, static UI, API를 모두 담당합니다. KV, D1, Durable
Objects, server-side transcoding은 사용하지 않습니다. `assets.run_worker_first=true`이므로
static asset도 Worker 인증을 우회하지 않습니다. R2는 binding으로만 접근하며 `r2.dev`와
R2 custom domain public access는 모두 꺼 둡니다.

별도 Cloudflare zone이 없는 계정은 production `workers.dev` hostname을 사용합니다.
`workers_dev=true`, `preview_urls=false`로 production 주소 하나만 만들고 Worker resource 전체에
Access를 활성화합니다. secret이나 Access가 아직 구성되지 않은 동안에도 Worker 자체 인증이
모든 요청을 `401`로 거부하므로 배포 순서 중 공개 노출 창이 생기지 않습니다.

관련 공식 문서: [Workers Static Assets binding](https://developers.cloudflare.com/workers/static-assets/binding/),
[Worker-first routing](https://developers.cloudflare.com/workers/static-assets/routing/worker-script/),
[Access for Workers](https://developers.cloudflare.com/workers/configuration/cloudflare-access/),
[R2 public buckets](https://developers.cloudflare.com/r2/buckets/public-buckets/).

## Single-owner authentication

Cloudflare dashboard에서 다음 조건을 그대로 적용합니다.

1. Identity provider는 GitHub OAuth만 활성화합니다. GitHub organization 연결은 필요하지
   않습니다.
2. Access application은 hostname 일부가 아니라 Worker resource 전체를 대상으로 만듭니다.
3. Allow policy는 `Emails` selector에 owner의 GitHub verified email 정확히 1개만 넣습니다.
4. 같은 policy에 `Require → Login Methods → GitHub`를 추가하고 session duration은 6시간으로
   설정합니다.
5. `Everyone`, domain-wide include, email OTP, Google, Bypass, Service Token은 추가하지 않습니다.
6. 실제 email, GitHub OAuth secret, Access AUD/token은 Git·Project·문서·UI에 기록하지 않습니다.

Access가 앞에서 막아도 Worker는 매 요청의 `Cf-Access-Jwt-Assertion` signature, issuer,
audience, expiry, token type, verified email을 다시 검사합니다. 값이 없거나 하나라도 다르면
static asset을 포함해 `401`로 fail closed합니다. 공식 기준은
[Access JWT validation](https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/authorization-cookie/validating-json/)과
[application token claims](https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/authorization-cookie/application-token/)입니다.

배포 환경 값은 repository variable이 아니라 Worker secret으로 넣습니다.

```bash
cd apps/player
npx wrangler secret put TEAM_DOMAIN
npx wrangler secret put POLICY_AUD
npx wrangler secret put ALLOWED_EMAIL
```

`TEAM_DOMAIN`은 `https://<team>.cloudflareaccess.com`, `POLICY_AUD`는 해당 Access
application AUD, `ALLOWED_EMAIL`은 GitHub가 검증한 owner email입니다. 실제 값은 shell
history에 argument로 쓰지 않고 각 prompt에서 입력합니다.

## Private R2 layout

Standard storage bucket 하나만 사용합니다(기본 템플릿은 `apps/player/wrangler.jsonc`의
`name: "m1-voice-review"`, `bucket_name: "m1-voice-private"`를 사용하므로 직접 배포 시
본인 Cloudflare 계정에 맞게 두 값을 변경하세요).

```text
catalog/t07-player-catalog.v1.json
audio/<object-id 첫 두 hex>/<opaque object-id>.opus
notes/<opaque catalog-id>.json
staging/<ephemeral upload>
```

- `object_id`는 `obj_` + random 128-bit lowercase hex이고 URL/path/hash에서 만들지 않습니다.
- Worker는 strict ID regex와 고정 prefix로만 key를 계산하며 LIST API를 노출하지 않습니다.
- published `audio/` key는 overwrite하지 않습니다. 새 audio는 항상 새 object ID를 만들고,
  upload 전 HEAD가 존재하면 실패하도록 운영합니다.
- catalog는 T07 schema와 cross-record invariant를 검증하고, `playback_audio`의 실제 object
  SHA-256/size/codec/frame/duration을 대조한 뒤 교체합니다.
- browser delivery는 mono Ogg/Opus 48kHz, 대략 64 kbps를 권장합니다. canonical 평가 WAV는
  R2 player bucket에 올리지 않고 Azure의 private artifact storage에 유지합니다.
- `staging/`은 7일 후 expire, incomplete multipart upload는 1일 후 abort하는 lifecycle을
  설정합니다. `audio/`와 `catalog/`에는 자동 만료를 걸지 않습니다.
- audio 응답은 `private, no-store`, same-origin이며 single byte Range만 `206`으로 제공합니다.
  malformed, multi-range, unsatisfiable은 `416`, `If-Range`는 명시적으로 미지원합니다.
- Worker는 R2 object metadata를 응답 Content-Type으로 신뢰하지 않고 항상 `audio/ogg`로
  고정하여 same-origin HTML 실행 가능성을 차단합니다.
- private catalog도 `private, no-store`로 전달하고 ETag/304를 사용하지 않아 전사와 object
  ID가 브라우저 디스크 cache에 남지 않게 합니다.
- 평가 API는 요청의 catalog ID가 현재 검증된 catalog와 일치하는지, evaluation item이
  실제 catalog에 있는지 서버에서 다시 확인합니다. v2 문서는 1차 판정, 네 가지 1–5점,
  언어별 문제 태그, 선택 메모를 한 레코드로 저장합니다. 문서는 최대 1 MiB, 개별 메모는
  4,000 Unicode code point/16 KiB로 제한하며 모든 응답은 `private, no-store`입니다.
- 기존 `t07-evaluation-notes.v1` 문서는 GET에서 메모를 그대로 v2 레코드로 변환해 보여 주고,
  첫 저장 때 현재 R2 ETag를 조건으로 같은 object를 v2로 원자적으로 승격합니다. v2 전환 전에는
  원본 object를 백업하여 이전 Worker로 되돌릴 때 복원할 수 있게 합니다.
- 저장은 현재 R2 ETag를 조건으로 한 read-modify-write입니다. 다른 Mac이 먼저 저장한 경우
  `409`를 반환하고 클라이언트가 최신 revision을 다시 읽으므로 조용한 덮어쓰기를 막습니다.
  브라우저는 명시적인 `저장` 동작에서만 PUT하며 Worker는 same-origin `Origin`을 요구합니다.

R2 Range 동작은 [Workers API reference](https://developers.cloudflare.com/r2/api/workers/workers-api-reference/)를
따릅니다.

## Catalog 교체 전 평가 이관

catalog 교체 전에는 로컬 planner로 현재 catalog/평가와 다음 catalog를 함께 검증합니다. 기본 동작은
항상 dry-run이며 R2를 읽거나 쓰지 않습니다. v1 메모와 v2 구조화 평가는 모두 v2 문서로 정규화하되,
양쪽 catalog에 같은 `evaluation_item_id`가 있고 평가 그룹의 전체 후보 집합도 그대로인 평가만
이관합니다. 모델·체크포인트·variant·reference·canonical/playback audio·생성 설정·metric profile을
포함한 후보 정체성이나 후보 수가 하나라도 바뀌면 같은 ID를 재사용한 오류로 보고 artifact를 만들지
않습니다. schema/cross-record invariant, 언어별 태그, catalog ID가 맞지 않아도 동일하게 종료합니다.

```bash
umask 077
npm --silent --prefix apps/player run plan:catalog-publish -- \
  --current-catalog "$private_current_catalog" \
  --next-catalog "$private_next_catalog" \
  --source-notes "$private_current_notes" \
  --v1-backup "$private_v1_backup" \
  --expected-v1-backup-sha256 "$expected_private_v1_backup_sha256" \
  --output-notes "$private_next_notes" \
  --output-plan "$private_safe_plan"
```

입력과 `--output-notes`는 평가 내용을 포함하므로 gitignored private 디렉터리의 독립된 `0600` regular
file로만 두며, helper도 group/other 권한이나 symlink가 있는 입력을 거부합니다. v1 backup은 source와
다른 경로와 inode에 있어야 합니다. `--output-notes`가 Git worktree 안에 있으면 생성 전에
`git check-ignore --no-index`로 실제 ignored path인지 확인하고, 확인되지 않으면 거부합니다. 출력 파일은
새 파일로 `0600` 생성되고 기존 파일을 덮어쓰지 않습니다.
표준 출력과 `--output-plan`에는 opaque catalog/evaluation ID, R2 key, count, diff, catalog SHA-256,
gate 상태만 들어가며 메모·문장·오디오 object ID나 경로는 포함하지 않습니다. 메모와 backup
내용에서 파생된 digest도 짧은 평가값의 추측 oracle이 될 수 있어 출력하지 않습니다. v1이 현재 notes라면 backup은
source와 byte-for-byte로 같을 때만 provenance를 확인합니다. 현재 notes가 v2라면 strict v1 schema
검증과 별도로, 작업자가 신뢰할 수 있는 기록에서 가져온 `--expected-v1-backup-sha256`가 실제 backup
hash와 일치해야 `v1_backup_provenance_verified=true` 및 `local_gates_passed=true`가 됩니다. backup이나
expected hash 없이도 diff와 migration artifact는 만들 수 있지만 local gate는 false입니다.
`npm --silent`는 npm이 private 입력 경로를 command banner로 다시 출력하지 않게 하므로 생략하지 않습니다.

중요: 이 버전은 strict local dry-run과 private migration artifact 생성만 지원합니다. 보고서의
`publish_status`는 항상 `blocked`이고 R2 read/write 함수나 성공 경로가 없습니다. 다음 항목은 아직
구현되지 않았으므로 이 helper 결과만으로 실제 catalog를 게시하면 안 됩니다.

- 다음 catalog가 참조하는 모든 remote audio object의 존재·byte size·SHA-256 검증
- 새 notes destination 부재 확인과 Worker R2 binding 기반 create-if-absent/catalog revision CAS
- 평가 저장 요청을 서버에서 배타적으로 막고 in-flight PUT까지 drain하는 Worker-enforced publish lock
- 위 gate 아래에서 migrated notes를 먼저 쓰고 catalog를 마지막에 promote하는 인증된 one-shot adapter

현재 설치된 Wrangler의 `r2 object put` 명령은 필요한 conditional write를 표현하지 못하므로 일반
`wrangler r2 object put` 두 번으로 대체하지 않습니다. 브라우저 tab을 수동으로 닫는 것만으로는
in-flight 저장과 다른 세션을 배제할 수 없으므로 exclusive drain gate의 대체 수단도 아닙니다.

## Deployment order

1. `apps/player/wrangler.jsonc`의 `name`과 `r2_buckets[].bucket_name`을 본인 Cloudflare 계정에
   맞게 변경하고, Workers Paid plan과 R2 Standard bucket을 준비한 뒤 bucket public access가
   꺼져 있는지 확인
2. 같은 R2 key를 새 schema로 승격하는 배포라면 현재 object를 gitignored private 경로에 `0600`으로
   내려받고, SHA-256·schema version·catalog ID·평가 수를 기록한 뒤 restore 대상 key를 확인
3. `workers_dev=true`, `preview_urls=false`로 Worker를 먼저 fail-closed 배포하고 비인증 `401` 확인
4. production Worker resource에 GitHub IdP와 single-owner Access policy 구성
5. Access application의 team domain과 AUD를 확인해 위 세 Worker secret 등록
6. 새 sample을 가리키는 catalog metadata와 notes migration artifact를 위 helper로 로컬 검증.
   helper는 Opus bytes를 열지 않으므로 remote audio 검증·exclusive drain·인증된 CAS adapter가
   모두 완료되기 전 catalog publish는 중단
7. owner 계정, 로그아웃 상태, 다른 GitHub 계정 순서로 실제 접근을 검증
8. 별도 zone을 연결할 때만 custom domain을 추가하고 동일 Access policy가 적용되는지 재검증
9. 선택 사항: 보호된 production URL(`https://<your-worker>.workers.dev` 또는 custom domain)은
   비공개 운영 메모에만 기록하고 공개 repository 메타데이터·문서에는 노출하지 않음

구 Worker로 롤백해야 한다면 먼저 현재 v2 object도 별도로 보존한 뒤 검증된 v1 backup을 같은
R2 key에 복원합니다. 이 경우 v2 전환 뒤 추가된 점수와 태그는 구 Worker에 표시되지 않으므로
v2 object를 삭제하지 않습니다.

### Synthetic bootstrap catalog

실제 학습 결과가 준비되기 전에는 공개-safe fixture에서 별도 synthetic Opus를 만들어 player와
Range delivery만 검증할 수 있습니다. 이 결과는 목소리·모델 품질 sample이 아니며 private R2에만
게시합니다.

```bash
demo_dir="$(mktemp -d -t m1-voice-demo)"
npm --prefix apps/player run build:synthetic-demo -- \
  ../../fixtures/public/t07-player-catalog.public.json "$demo_dir"
```

생성 catalog의 문장과 모델명은 synthetic deployment demo임을 명시합니다. 실제 checkpoint
artifact가 준비되면 같은 key의 catalog만 검증 후 교체하고, synthetic audio object는 삭제합니다.
빌더는 실행할 때마다 catalog, artifact, run, model, checkpoint와 audio object ID를 새로 발급해
이미 게시된 immutable object key를 덮어쓰지 않습니다.

직접 배포할 때는 `apps/player/wrangler.jsonc`의 `name`과 `bucket_name`을 본인 계정에 맞게
설정한 뒤 `https://<your-worker>.workers.dev` 주소로 운영합니다. production catalog에는
선별한 private 평가 샘플만 포함하며 raw WAV와 학습 입력은 R2 player bucket에 게시하지
않습니다. account/domain-specific secret은 repository가 아닌 Cloudflare Worker secret에만
유지하고 CI에서는 `wrangler deploy --dry-run`까지만 수행합니다.

## Cost guardrail

2026년 8월 기준 Workers Paid 기본 요금은 월 $5이고, 월 1,000만 Worker request와
3,000만 CPU-ms가 포함됩니다. 이 player는 static asset까지 JWT를 검사하기 위해
`run_worker_first=true`를 사용하므로 UI asset 요청도 무료 static-only 경로가 아니라 포함량을
소비합니다. 그래도 GitHub 소유자 한 명의 정상적인 청취량은 포함량보다 매우 작으므로 예상
월 비용은 기본 $5이며, 포함량을 넘으면 request와 CPU overage가 생길 수 있습니다.

R2 Standard는 별도 free tier(10 GB-month, Class A 1M, Class B 10M, Internet egress 무료)를
가지므로 curated Opus sample과 catalog는 추가 비용 없이 운영될 것으로 예상합니다. Access도
50명 미만 팀의 free plan 범위입니다.

- Worker request/CPU와 R2 storage/Class A/Class B에 usage notification을 설정하고 월별 사용량 확인
- Worker invocation CPU 상한을 50 ms로 두어 비정상적인 단일 요청의 compute 사용을 제한
- player에는 curated sample만 올리고 전체 학습 음성은 별도 private artifact storage(예: Azure Blob)에 유지
- server transcoding, public bucket, KV/D1/DO를 추가하지 않음

가격은 변경될 수 있으므로 배포 때 [Workers pricing](https://developers.cloudflare.com/workers/platform/pricing/)과
[R2 pricing](https://developers.cloudflare.com/r2/pricing/)을 다시 확인합니다.
