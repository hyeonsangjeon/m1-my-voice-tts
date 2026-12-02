// @vitest-environment node

import publicFixture from "../../../fixtures/public/t07-player-catalog.public.json";
import {describe, expect, it, vi} from "vitest";

import {
  emptyEvaluationEntry,
  type EvaluationEntry,
  type EvaluationIssueTag,
  type EvaluationRatings,
} from "../shared/notes";
import {serveNotes} from "./notes";
import type {Env} from "./env";

const ORIGIN = "https://voice.example.com";
const CATALOG_KEY = "catalog/t07-player-catalog.v1.json";
const CATALOG_ID = publicFixture.catalog_id;
const NOTES_KEY = `notes/${CATALOG_ID}.json`;
const EVALUATION_ITEM_IDS = [
  ...new Set(publicFixture.artifacts.map((artifact) => artifact.evaluation_item_id)),
];
const EVALUATION_ITEM_ID = EVALUATION_ITEM_IDS[0];
const SECOND_EVALUATION_ITEM_ID = EVALUATION_ITEM_IDS[1];
const ENGLISH_EVALUATION_ITEM_ID = publicFixture.artifacts.find(
  (artifact) => artifact.language === "en-US",
)?.evaluation_item_id;
if (!ENGLISH_EVALUATION_ITEM_ID) throw new Error("English fixture evaluation is missing");
const UNKNOWN_EVALUATION_ITEM_ID = "eval_ffffffffffffffffffffffffffffffff";
const OTHER_CATALOG_ID = "cat_ffffffffffffffffffffffffffffffff";

type R2PutValue = Parameters<R2Bucket["put"]>[1];

interface BodyObjectOptions {
  etag?: string;
  key: string;
  payload?: unknown;
  size?: number;
  text?: string;
}

function bodyObject({
  etag = "object-etag",
  key,
  payload,
  size,
  text: explicitText,
}: BodyObjectOptions): R2ObjectBody {
  const text = explicitText ?? JSON.stringify(payload);
  const bytes = new TextEncoder().encode(text);
  return {
    key,
    version: "version-1",
    size: size ?? bytes.byteLength,
    etag,
    httpEtag: `"${etag}"`,
    checksums: {toJSON: () => ({})},
    uploaded: new Date(0),
    httpMetadata: {contentType: "application/json"},
    customMetadata: {},
    range: undefined,
    storageClass: "Standard",
    ssecKeyMd5: undefined,
    writeHttpMetadata(headers: Headers) {
      headers.set("Content-Type", "application/json");
    },
    body: new Response(bytes).body,
    bodyUsed: false,
    arrayBuffer: async () => bytes.slice().buffer,
    bytes: async () => bytes.slice(),
    text: async () => text,
    json: async <T>() => JSON.parse(text) as T,
    blob: async () => new Blob([bytes], {type: "application/json"}),
  } as R2ObjectBody;
}

function metadataObject(key: string, etag: string): R2Object {
  return {
    key,
    version: "version-2",
    size: 1,
    etag,
    httpEtag: `"${etag}"`,
    checksums: {toJSON: () => ({})},
    uploaded: new Date(1),
    httpMetadata: {contentType: "application/json"},
    customMetadata: {},
    range: undefined,
    storageClass: "Standard",
    ssecKeyMd5: undefined,
    writeHttpMetadata(headers: Headers) {
      headers.set("Content-Type", "application/json");
    },
  } as R2Object;
}

function catalogObject(
  payload: unknown = publicFixture,
  options: {size?: number; text?: string} = {},
): R2ObjectBody {
  return bodyObject({
    key: CATALOG_KEY,
    payload,
    size: options.size,
    text: options.text,
    etag: "catalog-etag",
  });
}

function evaluationEntry(
  overrides: Partial<Omit<EvaluationEntry, "ratings">> & {
    ratings?: Partial<EvaluationRatings>;
  } = {},
): EvaluationEntry {
  const empty = emptyEvaluationEntry();
  return {
    ...empty,
    ...overrides,
    ratings: {...empty.ratings, ...overrides.ratings},
    issue_tags: [...(overrides.issue_tags ?? empty.issue_tags)],
  };
}

function legacyNotesDocument(
  notes: Record<string, string>,
  catalogId = CATALOG_ID,
): Record<string, unknown> {
  return {
    schema_version: "t07-evaluation-notes.v1",
    catalog_id: catalogId,
    notes,
  };
}

function evaluationsDocument(
  evaluations: Record<string, unknown>,
  catalogId = CATALOG_ID,
): Record<string, unknown> {
  return {
    schema_version: "t07-evaluation-notes.v2",
    catalog_id: catalogId,
    evaluations,
  };
}

function notesObject(
  payload: unknown = evaluationsDocument({}),
  options: {etag?: string; size?: number; text?: string} = {},
): R2ObjectBody {
  return bodyObject({
    key: NOTES_KEY,
    payload,
    size: options.size,
    text: options.text,
    etag: options.etag ?? "notes-etag",
  });
}

interface StorageOptions {
  catalog?: R2ObjectBody | null;
  getError?: Error;
  notes?: R2ObjectBody | null;
  putError?: Error;
  putResult?: R2Object | null;
}

function makeEnv(options: StorageOptions = {}) {
  const catalog = options.catalog === undefined ? catalogObject() : options.catalog;
  const notes = options.notes === undefined ? null : options.notes;
  const putResult = options.putResult === undefined
    ? metadataObject(NOTES_KEY, "written-etag")
    : options.putResult;
  const get = vi.fn(async (key: string): Promise<R2ObjectBody | null> => {
    if (options.getError) throw options.getError;
    if (key === CATALOG_KEY) return catalog;
    if (key === NOTES_KEY) return notes;
    return null;
  });
  const put = vi.fn(async (
    _key: string,
    _value: R2PutValue,
    _putOptions?: R2PutOptions,
  ): Promise<R2Object | null> => {
    if (options.putError) throw options.putError;
    return putResult;
  });
  const bucket = {
    get: get as R2Bucket["get"],
    put: put as R2Bucket["put"],
  } as Pick<R2Bucket, "get" | "put">;
  const env = {
    ASSETS: {fetch: vi.fn()},
    PRIVATE_AUDIO: bucket as R2Bucket,
    TEAM_DOMAIN: "https://voice-team.cloudflareaccess.com",
    POLICY_AUD: "audience-id",
    ALLOWED_EMAIL: "owner@example.com",
  } as unknown as Env;
  return {env, get, put};
}

function getRequest(query = `catalog_id=${CATALOG_ID}`): Request {
  const suffix = query.length > 0 ? `?${query}` : "";
  return new Request(`${ORIGIN}/api/notes${suffix}`);
}

function savePayload(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    catalog_id: CATALOG_ID,
    evaluation_item_id: EVALUATION_ITEM_ID,
    evaluation: evaluationEntry({
      decision: "good",
      ratings: {overall: 4},
      issue_tags: ["pitch_high"],
      note: "자연스러운 억양",
    }),
    revision: null,
    ...overrides,
  };
}

function putRequest(
  payload: unknown = savePayload(),
  options: {contentType?: string | null; origin?: string | null; rawBody?: string} = {},
): Request {
  const headers = new Headers();
  if (options.contentType !== null) {
    headers.set("Content-Type", options.contentType ?? "application/json");
  }
  if (options.origin !== null) headers.set("Origin", options.origin ?? ORIGIN);
  return new Request(`${ORIGIN}/api/notes`, {
    method: "PUT",
    headers,
    body: options.rawBody ?? JSON.stringify(payload),
  });
}

function expectSecureNoStoreJson(response: Response): void {
  expect(response.headers.get("Cache-Control")).toBe("private, no-store");
  expect(response.headers.get("Content-Type")).toBe("application/json; charset=utf-8");
  expect(response.headers.get("Cross-Origin-Resource-Policy")).toBe("same-origin");
  expect(response.headers.get("X-Content-Type-Options")).toBe("nosniff");
  expect(response.headers.get("ETag")).toBeNull();
  expect(response.headers.get("Access-Control-Allow-Origin")).toBeNull();
}

async function putValueText(value: R2PutValue): Promise<string> {
  if (value === null) return "";
  if (typeof value === "string") return value;
  if (value instanceof Blob) return value.text();
  if (value instanceof ArrayBuffer) return new TextDecoder().decode(value);
  if (ArrayBuffer.isView(value)) {
    return new TextDecoder().decode(
      new Uint8Array(value.buffer, value.byteOffset, value.byteLength),
    );
  }
  return new Response(value).text();
}

describe("private structured evaluations endpoint", () => {
  it("returns a strict empty v2 response when the current catalog has no notes object", async () => {
    const {env, get, put} = makeEnv();
    const response = await serveNotes(getRequest(), env);

    expect(response.status).toBe(200);
    expectSecureNoStoreJson(response);
    expect(await response.json()).toEqual({
      schema_version: "t07-evaluation-notes-response.v2",
      catalog_id: CATALOG_ID,
      revision: null,
      evaluations: {},
    });
    expect(get).toHaveBeenNthCalledWith(1, CATALOG_KEY);
    expect(get).toHaveBeenNthCalledWith(2, NOTES_KEY);
    expect(put).not.toHaveBeenCalled();
  });

  it("normalizes strict legacy v1 notes into v2 entries without writing on GET", async () => {
    const legacyNotes = {
      [EVALUATION_ITEM_ID]: "  첫 번째 메모\n",
      [SECOND_EVALUATION_ITEM_ID]: "두 번째 메모",
    };
    const {env, put} = makeEnv({
      notes: notesObject(legacyNotesDocument(legacyNotes), {etag: "revision-7"}),
    });

    const response = await serveNotes(getRequest(), env);

    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      schema_version: "t07-evaluation-notes-response.v2",
      catalog_id: CATALOG_ID,
      revision: "revision-7",
      evaluations: {
        [EVALUATION_ITEM_ID]: evaluationEntry({note: "  첫 번째 메모\n"}),
        [SECOND_EVALUATION_ITEM_ID]: evaluationEntry({note: "두 번째 메모"}),
      },
    });
    expect(put).not.toHaveBeenCalled();
  });

  it("serves a validated v2 document and exposes only the opaque R2 revision", async () => {
    const storedEvaluations = {
      [EVALUATION_ITEM_ID]: evaluationEntry({
        decision: "hold",
        ratings: {tone_stability: 3},
        issue_tags: ["tone_unstable"],
        note: "조금 흔들림",
      }),
    };
    const {env} = makeEnv({
      notes: notesObject(evaluationsDocument(storedEvaluations), {etag: "revision-8"}),
    });

    const response = await serveNotes(getRequest(), env);

    expect(response.status).toBe(200);
    expectSecureNoStoreJson(response);
    expect(await response.json()).toEqual({
      schema_version: "t07-evaluation-notes-response.v2",
      catalog_id: CATALOG_ID,
      revision: "revision-8",
      evaluations: storedEvaluations,
    });
  });

  it.each([
    ["missing", ""],
    ["malformed", "catalog_id=not-a-catalog"],
    ["duplicated", `catalog_id=${CATALOG_ID}&catalog_id=${CATALOG_ID}`],
    ["with an unknown extra parameter", `catalog_id=${CATALOG_ID}&debug=true`],
  ])("rejects a %s GET query before reading storage", async (_label, query) => {
    const {env, get, put} = makeEnv();
    const response = await serveNotes(getRequest(query), env);

    expect(response.status).toBe(400);
    expectSecureNoStoreJson(response);
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  it("rejects a requested catalog that is no longer current", async () => {
    const {env, get, put} = makeEnv();
    const response = await serveNotes(
      getRequest(`catalog_id=${OTHER_CATALOG_ID}`),
      env,
    );

    expect(response.status).toBe(409);
    expectSecureNoStoreJson(response);
    expect(get).toHaveBeenCalledOnce();
    expect(get).toHaveBeenCalledWith(CATALOG_KEY);
    expect(put).not.toHaveBeenCalled();
  });

  it.each([
    ["missing", null],
    ["oversized", catalogObject(publicFixture, {size: 6 * 1024 * 1024})],
    ["malformed JSON", catalogObject(undefined, {text: "{"})],
    [
      "invalid",
      catalogObject({...publicFixture, private_storage_url: "r2://private/catalog"}),
    ],
  ])("fails closed when the current catalog is %s", async (_label, catalog) => {
    const {env, put} = makeEnv({catalog});
    const response = await serveNotes(getRequest(), env);

    expect(response.status).toBe(503);
    expectSecureNoStoreJson(response);
    expect(put).not.toHaveBeenCalled();
  });

  it.each([
    ["oversized", notesObject(undefined, {size: 6 * 1024 * 1024})],
    ["malformed JSON", notesObject(undefined, {text: "{"})],
    ["v1 for another catalog", notesObject(legacyNotesDocument({}, OTHER_CATALOG_ID))],
    ["v2 for another catalog", notesObject(evaluationsDocument({}, OTHER_CATALOG_ID))],
    [
      "for an unknown evaluation item",
      notesObject(evaluationsDocument({
        [UNKNOWN_EVALUATION_ITEM_ID]: evaluationEntry({note: "untrusted"}),
      })),
    ],
    [
      "with unknown fields",
      notesObject({...evaluationsDocument({}), storage_url: "r2://private/notes"}),
    ],
    [
      "with an empty persisted entry",
      notesObject(evaluationsDocument({
        [EVALUATION_ITEM_ID]: evaluationEntry(),
      })),
    ],
    [
      "with a language-mismatched tag",
      notesObject(evaluationsDocument({
        [EVALUATION_ITEM_ID]: evaluationEntry({
          issue_tags: ["english_konglish"],
        }),
      })),
    ],
  ])("fails closed when stored evaluations are %s", async (_label, notes) => {
    const {env, put} = makeEnv({notes});
    const response = await serveNotes(getRequest(), env);

    expect(response.status).toBe(503);
    expectSecureNoStoreJson(response);
    expect(put).not.toHaveBeenCalled();
  });

  it("maps storage read failures to a closed response", async () => {
    const {env} = makeEnv({getError: new Error("R2 unavailable")});
    const response = await serveNotes(getRequest(), env);

    expect(response.status).toBe(503);
    expectSecureNoStoreJson(response);
  });

  it("creates the first structured evaluation with an object-absence precondition", async () => {
    const evaluation = evaluationEntry({
      decision: "good",
      ratings: {overall: 4},
      issue_tags: ["pitch_high"],
      note: "자연스러운 억양",
    });
    const {env, put} = makeEnv({
      putResult: metadataObject(NOTES_KEY, "created-revision"),
    });
    const response = await serveNotes(putRequest(savePayload({evaluation})), env);

    expect(response.status).toBe(200);
    expectSecureNoStoreJson(response);
    expect(await response.json()).toEqual({
      schema_version: "t07-evaluation-notes-response.v2",
      catalog_id: CATALOG_ID,
      revision: "created-revision",
      evaluations: {[EVALUATION_ITEM_ID]: evaluation},
    });
    expect(put).toHaveBeenCalledOnce();
    const [key, value, options] = put.mock.calls[0];
    expect(key).toBe(NOTES_KEY);
    expect(JSON.parse(await putValueText(value))).toEqual(
      evaluationsDocument({[EVALUATION_ITEM_ID]: evaluation}),
    );
    expect(options).toEqual(expect.objectContaining({
      onlyIf: {etagDoesNotMatch: "*"},
      httpMetadata: expect.objectContaining({
        contentType: "application/json; charset=utf-8",
        cacheControl: "private, no-store",
      }),
    }));
  });

  it("atomically upgrades legacy v1 and preserves every existing note", async () => {
    const legacyNotes = {
      [EVALUATION_ITEM_ID]: "이전 메모",
      [SECOND_EVALUATION_ITEM_ID]: "유지할 메모",
    };
    const replacement = evaluationEntry({
      decision: "hold",
      ratings: {overall: 3, pronunciation_fluency: 2},
      issue_tags: ["ending_slurred"],
      note: "수정한 메모",
    });
    const {env, put} = makeEnv({
      notes: notesObject(legacyNotesDocument(legacyNotes), {
        etag: "legacy-revision",
      }),
      putResult: metadataObject(NOTES_KEY, "v2-revision"),
    });
    const response = await serveNotes(putRequest(savePayload({
      evaluation: replacement,
      revision: "legacy-revision",
    })), env);

    const expectedEvaluations = {
      [EVALUATION_ITEM_ID]: replacement,
      [SECOND_EVALUATION_ITEM_ID]: evaluationEntry({note: "유지할 메모"}),
    };
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      schema_version: "t07-evaluation-notes-response.v2",
      catalog_id: CATALOG_ID,
      revision: "v2-revision",
      evaluations: expectedEvaluations,
    });
    const [key, value, options] = put.mock.calls[0];
    expect(key).toBe(NOTES_KEY);
    expect(JSON.parse(await putValueText(value))).toEqual(
      evaluationsDocument(expectedEvaluations),
    );
    expect(options).toEqual(expect.objectContaining({
      onlyIf: {etagMatches: "legacy-revision"},
    }));
  });

  it("merges one v2 evaluation without losing other structured entries", async () => {
    const storedEvaluations = {
      [EVALUATION_ITEM_ID]: evaluationEntry({note: "이전 메모"}),
      [SECOND_EVALUATION_ITEM_ID]: evaluationEntry({
        decision: "good",
        ratings: {tone_stability: 5},
        note: "유지할 메모",
      }),
    };
    const replacement = evaluationEntry({
      decision: "drop",
      ratings: {overall: 1},
      issue_tags: ["audio_cutoff"],
      note: "잘림",
    });
    const {env, put} = makeEnv({
      notes: notesObject(evaluationsDocument(storedEvaluations), {
        etag: "previous-revision",
      }),
      putResult: metadataObject(NOTES_KEY, "next-revision"),
    });
    const response = await serveNotes(putRequest(savePayload({
      evaluation: replacement,
      revision: "previous-revision",
    })), env);

    const expectedEvaluations = {
      ...storedEvaluations,
      [EVALUATION_ITEM_ID]: replacement,
    };
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      schema_version: "t07-evaluation-notes-response.v2",
      catalog_id: CATALOG_ID,
      revision: "next-revision",
      evaluations: expectedEvaluations,
    });
    const [key, value, options] = put.mock.calls[0];
    expect(key).toBe(NOTES_KEY);
    expect(JSON.parse(await putValueText(value))).toEqual(
      evaluationsDocument(expectedEvaluations),
    );
    expect(options).toEqual(expect.objectContaining({
      onlyIf: {etagMatches: "previous-revision"},
    }));
  });

  it("deletes a fully empty entry while preserving other evaluations", async () => {
    const storedEvaluations = {
      [EVALUATION_ITEM_ID]: evaluationEntry({note: "삭제할 메모"}),
      [SECOND_EVALUATION_ITEM_ID]: evaluationEntry({
        decision: "good",
        note: "유지할 메모",
      }),
    };
    const {env, put} = makeEnv({
      notes: notesObject(evaluationsDocument(storedEvaluations), {
        etag: "previous-revision",
      }),
    });
    const response = await serveNotes(putRequest(savePayload({
      evaluation: emptyEvaluationEntry(),
      revision: "previous-revision",
    })), env);

    const expectedEvaluations = {
      [SECOND_EVALUATION_ITEM_ID]: storedEvaluations[SECOND_EVALUATION_ITEM_ID],
    };
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      schema_version: "t07-evaluation-notes-response.v2",
      catalog_id: CATALOG_ID,
      revision: "written-etag",
      evaluations: expectedEvaluations,
    });
    const stored = JSON.parse(await putValueText(put.mock.calls[0][1]));
    expect(stored).toEqual(evaluationsDocument(expectedEvaluations));
  });

  it.each([
    ["malformed JSON", undefined, "{"],
    ["an array", [], undefined],
    ["a missing field", savePayload({revision: undefined}), undefined],
    ["an unknown request field", {...savePayload(), debug: true}, undefined],
    ["an invalid revision", savePayload({revision: "quoted-\"etag\""}), undefined],
    [
      "an invalid decision",
      savePayload({evaluation: evaluationEntry({decision: "maybe" as "good"})}),
      undefined,
    ],
    [
      "an unknown evaluation field",
      savePayload({evaluation: {...evaluationEntry({note: "메모"}), debug: true}}),
      undefined,
    ],
    [
      "an unknown ratings field",
      savePayload({
        evaluation: {
          ...evaluationEntry({note: "메모"}),
          ratings: {...evaluationEntry().ratings, naturalness: 5},
        },
      }),
      undefined,
    ],
    [
      "a missing ratings field",
      savePayload({
        evaluation: {
          ...evaluationEntry({note: "메모"}),
          ratings: {
            overall: 5,
            speaker_similarity: null,
            pronunciation_fluency: null,
          },
        },
      }),
      undefined,
    ],
    [
      "forbidden control text",
      savePayload({evaluation: evaluationEntry({note: "safe\u202Eunsafe"})}),
      undefined,
    ],
    [
      "terminal control text",
      savePayload({evaluation: evaluationEntry({note: "safe\u001Bunsafe"})}),
      undefined,
    ],
  ])("rejects a PUT body containing %s", async (_label, payload, rawBody) => {
    const {env, put} = makeEnv();
    const response = await serveNotes(putRequest(payload, {rawBody}), env);

    expect(response.status).toBe(400);
    expectSecureNoStoreJson(response);
    expect(put).not.toHaveBeenCalled();
  });

  it.each([
    ["zero", 0],
    ["above five", 6],
    ["fractional", 2.5],
    ["numeric string", "5"],
  ])("rejects a %s structured rating", async (_label, rating) => {
    const invalidRatings = {...evaluationEntry().ratings, overall: rating};
    const {env, get, put} = makeEnv();
    const response = await serveNotes(putRequest(savePayload({
      evaluation: {
        ...evaluationEntry({note: "메모"}),
        ratings: invalidRatings,
      },
    })), env);

    expect(response.status).toBe(400);
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  it.each([
    ["unknown", EVALUATION_ITEM_ID, ["unknown_tag"]],
    ["duplicate", EVALUATION_ITEM_ID, ["pitch_high", "pitch_high"]],
    ["English-only tag on Korean", EVALUATION_ITEM_ID, ["english_konglish"]],
    ["Korean-only tag on English", ENGLISH_EVALUATION_ITEM_ID, ["korean_articulation"]],
  ])("rejects a %s issue-tag list", async (_label, evaluationItemId, tags) => {
    const {env, put} = makeEnv();
    const response = await serveNotes(putRequest(savePayload({
      evaluation_item_id: evaluationItemId,
      evaluation: evaluationEntry({
        issue_tags: tags as EvaluationIssueTag[],
        note: "메모",
      }),
    })), env);

    expect(response.status).toBe(400);
    expectSecureNoStoreJson(response);
    expect(put).not.toHaveBeenCalled();
  });

  it.each([
    [EVALUATION_ITEM_ID, ["korean_articulation", "korean_final_consonant"]],
    [ENGLISH_EVALUATION_ITEM_ID, ["english_konglish", "english_stress"]],
  ])("accepts language-specific tags for %s", async (evaluationItemId, tags) => {
    const {env, put} = makeEnv();
    const response = await serveNotes(putRequest(savePayload({
      evaluation_item_id: evaluationItemId,
      evaluation: evaluationEntry({
        issue_tags: tags as EvaluationIssueTag[],
        note: "언어별 태그",
      }),
    })), env);

    expect(response.status).toBe(200);
    expect(put).toHaveBeenCalledOnce();
  });

  it.each([null, "text/plain", "application/json-patch+json"])(
    "rejects unsupported PUT content type %s",
    async (contentType) => {
      const {env, put} = makeEnv();
      const response = await serveNotes(putRequest(savePayload(), {contentType}), env);

      expect(response.status).toBe(415);
      expectSecureNoStoreJson(response);
      expect(put).not.toHaveBeenCalled();
    },
  );

  it.each([
    ["a cross-origin Origin", "https://evil.example"],
    ["an opaque Origin", "null"],
    ["a missing Origin", null],
  ])("rejects %s before touching storage", async (_label, origin) => {
    const {env, get, put} = makeEnv();
    const response = await serveNotes(putRequest(savePayload(), {origin}), env);

    expect(response.status).toBe(403);
    expectSecureNoStoreJson(response);
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  it("rejects an oversized PUT body without persisting it", async () => {
    const {env, put} = makeEnv();
    const response = await serveNotes(putRequest(savePayload({
      evaluation: evaluationEntry({note: "x".repeat(1024 * 1024)}),
    })), env);

    expect(response.status).toBe(413);
    expectSecureNoStoreJson(response);
    expect(put).not.toHaveBeenCalled();
  });

  it("rejects PUTs for a catalog that is no longer current", async () => {
    const {env, get, put} = makeEnv();
    const response = await serveNotes(putRequest(savePayload({
      catalog_id: OTHER_CATALOG_ID,
    })), env);

    expect(response.status).toBe(409);
    expectSecureNoStoreJson(response);
    expect(get).toHaveBeenCalledOnce();
    expect(get).toHaveBeenCalledWith(CATALOG_KEY);
    expect(put).not.toHaveBeenCalled();
  });

  it("rejects unknown evaluation item IDs from otherwise valid PUTs", async () => {
    const {env, put} = makeEnv();
    const response = await serveNotes(putRequest(savePayload({
      evaluation_item_id: UNKNOWN_EVALUATION_ITEM_ID,
    })), env);

    expect(response.status).toBe(400);
    expectSecureNoStoreJson(response);
    expect(put).not.toHaveBeenCalled();
  });

  it.each([
    [
      "a stale revision",
      notesObject(evaluationsDocument({}), {etag: "current-revision"}),
      "stale-revision",
    ],
    [
      "a missing revision",
      notesObject(evaluationsDocument({}), {etag: "current-revision"}),
      null,
    ],
    ["a revision for a missing object", null, "stale-revision"],
  ])("rejects %s before attempting a conditional write", async (_label, notes, revision) => {
    const {env, put} = makeEnv({notes});
    const response = await serveNotes(putRequest(savePayload({revision})), env);

    expect(response.status).toBe(409);
    expectSecureNoStoreJson(response);
    expect(put).not.toHaveBeenCalled();
  });

  it("maps a failed R2 conditional write to a stale revision conflict", async () => {
    const {env, put} = makeEnv({
      notes: notesObject(evaluationsDocument({}), {etag: "current-revision"}),
      putResult: null,
    });
    const response = await serveNotes(putRequest(savePayload({
      revision: "current-revision",
    })), env);

    expect(response.status).toBe(409);
    expectSecureNoStoreJson(response);
    expect(put).toHaveBeenCalledOnce();
    expect(put.mock.calls[0][2]).toEqual(expect.objectContaining({
      onlyIf: {etagMatches: "current-revision"},
    }));
  });

  it("maps storage write failures to a closed response", async () => {
    const {env} = makeEnv({putError: new Error("R2 unavailable")});
    const response = await serveNotes(putRequest(), env);

    expect(response.status).toBe(503);
    expectSecureNoStoreJson(response);
  });

  it.each(["POST", "PATCH", "DELETE"])(
    "rejects the unsupported %s method",
    async (method) => {
      const {env, get, put} = makeEnv();
      const response = await serveNotes(new Request(`${ORIGIN}/api/notes`, {method}), env);

      expect(response.status).toBe(405);
      expect(response.headers.get("Allow")).toBe("GET, PUT");
      expectSecureNoStoreJson(response);
      expect(get).not.toHaveBeenCalled();
      expect(put).not.toHaveBeenCalled();
    },
  );
});
