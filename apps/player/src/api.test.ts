import {afterEach, describe, expect, it, vi} from "vitest";

import type {EvaluationEntry} from "../shared/notes";
import {
  fetchEvaluationNotes,
  NotesError,
  saveEvaluationNote,
} from "./api";

const CATALOG_ID = "cat_00000000000000000000000000000001";
const EVALUATION_ITEM_ID = "eval_00000000000000000000000000000001";

const EVALUATION: EvaluationEntry = {
  decision: "hold",
  ratings: {
    overall: 3,
    speaker_similarity: 4,
    pronunciation_fluency: 2,
    tone_stability: 3,
  },
  issue_tags: ["english_konglish", "pitch_high"],
  note: "수정한 메모",
};

function notesResponse(overrides: Record<string, unknown> = {}) {
  return {
    schema_version: "t07-evaluation-notes-response.v2",
    catalog_id: CATALOG_ID,
    revision: "revision-1",
    evaluations: {[EVALUATION_ITEM_ID]: EVALUATION},
    ...overrides,
  };
}

describe("evaluation notes API client", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("loads the current catalog evaluations with same-origin private credentials", async () => {
    vi.stubEnv("VITE_USE_WORKER", "true");
    const fetchMock = vi.fn<typeof fetch>(async () => Response.json(notesResponse()));
    vi.stubGlobal("fetch", fetchMock);

    await expect(fetchEvaluationNotes(CATALOG_ID)).resolves.toEqual(notesResponse());
    expect(fetchMock).toHaveBeenCalledWith(
      `/api/notes?catalog_id=${CATALOG_ID}`,
      expect.objectContaining({
        credentials: "same-origin",
        headers: {Accept: "application/json"},
      }),
    );
  });

  it("sends exactly one explicit structured evaluation with its server revision", async () => {
    vi.stubEnv("VITE_USE_WORKER", "true");
    const fetchMock = vi.fn<typeof fetch>(async () => Response.json(notesResponse({
      revision: "revision-2",
    })));
    vi.stubGlobal("fetch", fetchMock);

    await saveEvaluationNote({
      catalogId: CATALOG_ID,
      evaluationItemId: EVALUATION_ITEM_ID,
      evaluation: EVALUATION,
      revision: "revision-1",
    });

    expect(fetchMock).toHaveBeenCalledOnce();
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/notes");
    expect(init).toEqual(expect.objectContaining({
      method: "PUT",
      credentials: "same-origin",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
    }));
    expect(JSON.parse(String(init?.body))).toEqual({
      catalog_id: CATALOG_ID,
      evaluation_item_id: EVALUATION_ITEM_ID,
      evaluation: EVALUATION,
      revision: "revision-1",
    });
  });

  it("rejects HTTP errors and strict-schema violations instead of trusting the server", async () => {
    vi.stubEnv("VITE_USE_WORKER", "true");
    vi.stubGlobal("fetch", vi.fn(async () =>
      Response.json({error: "notes_changed"}, {status: 409}),
    ));
    await expect(fetchEvaluationNotes(CATALOG_ID)).rejects.toEqual(
      expect.objectContaining<Partial<NotesError>>({
        name: "NotesError",
        status: 409,
        code: "notes_changed",
      }),
    );

    vi.stubGlobal("fetch", vi.fn(async () =>
      Response.json(notesResponse({storage_url: "https://example.invalid/private"})),
    ));
    await expect(fetchEvaluationNotes(CATALOG_ID)).rejects.toEqual(
      expect.objectContaining<Partial<NotesError>>({name: "NotesError"}),
    );

    vi.stubGlobal("fetch", vi.fn(async () =>
      Response.json(notesResponse({catalog_id: "cat_ffffffffffffffffffffffffffffffff"})),
    ));
    await expect(fetchEvaluationNotes(CATALOG_ID)).rejects.toEqual(
      expect.objectContaining<Partial<NotesError>>({name: "NotesError"}),
    );
  });

  it("preserves the worker error code for save conflict handling", async () => {
    vi.stubEnv("VITE_USE_WORKER", "true");
    vi.stubGlobal("fetch", vi.fn(async () =>
      Response.json({error: "catalog_changed"}, {status: 409}),
    ));

    await expect(saveEvaluationNote({
      catalogId: CATALOG_ID,
      evaluationItemId: EVALUATION_ITEM_ID,
      evaluation: EVALUATION,
      revision: "revision-1",
    })).rejects.toEqual(
      expect.objectContaining<Partial<NotesError>>({
        name: "NotesError",
        status: 409,
        code: "catalog_changed",
      }),
    );
  });
});
