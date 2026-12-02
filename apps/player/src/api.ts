import publicFixture from "../../../fixtures/public/t07-player-catalog.public.json";

import {isPlayerCatalog, type PlayerCatalog} from "../shared/contracts";
import {
  EVALUATION_NOTES_RESPONSE_SCHEMA_VERSION,
  isEmptyEvaluationEntry,
  isEvaluationNotesResponse,
  type EvaluationEntry,
  type EvaluationNotesResponse,
} from "../shared/notes";

export class CatalogError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message);
    this.name = "CatalogError";
  }
}

export class NotesError extends Error {
  constructor(
    message: string,
    readonly status?: number,
    readonly code?: string,
  ) {
    super(message);
    this.name = "NotesError";
  }
}

export interface SaveEvaluationNoteInput {
  catalogId: string;
  evaluationItemId: string;
  evaluation: EvaluationEntry;
  revision: string | null;
}

const demoNotes = new Map<
  string,
  {revision: string | null; evaluations: Record<string, EvaluationEntry>}
>();
let demoRevision = 0;

function fixtureCatalog(): PlayerCatalog {
  if (!isPlayerCatalog(publicFixture)) {
    throw new CatalogError("Public fixture does not match the player contract");
  }
  return publicFixture;
}

export async function fetchCatalog(signal?: AbortSignal): Promise<PlayerCatalog> {
  if (import.meta.env.DEV && import.meta.env.VITE_USE_WORKER !== "true") {
    return fixtureCatalog();
  }

  const response = await fetch("/api/catalog", {
    credentials: "same-origin",
    headers: {Accept: "application/json"},
    signal,
  });
  if (!response.ok) {
    throw new CatalogError("Catalog request failed", response.status);
  }

  const payload: unknown = await response.json();
  if (!isPlayerCatalog(payload)) {
    throw new CatalogError("Catalog response is invalid");
  }
  return payload;
}

function demoNotesResponse(catalogId: string): EvaluationNotesResponse {
  const current = demoNotes.get(catalogId) ?? {revision: null, evaluations: {}};
  return {
    schema_version: EVALUATION_NOTES_RESPONSE_SCHEMA_VERSION,
    catalog_id: catalogId,
    revision: current.revision,
    evaluations: {...current.evaluations},
  };
}

async function notesHttpError(response: Response, message: string): Promise<NotesError> {
  let code: string | undefined;
  try {
    const payload: unknown = await response.json();
    if (
      typeof payload === "object" &&
      payload !== null &&
      !Array.isArray(payload) &&
      typeof (payload as Record<string, unknown>).error === "string"
    ) {
      code = (payload as Record<string, unknown>).error as string;
    }
  } catch {
    // Preserve the HTTP status even when an intermediary returns a non-JSON error page.
  }
  return new NotesError(message, response.status, code);
}

export async function fetchEvaluationNotes(
  catalogId: string,
  signal?: AbortSignal,
): Promise<EvaluationNotesResponse> {
  if (import.meta.env.DEV && import.meta.env.VITE_USE_WORKER !== "true") {
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    return demoNotesResponse(catalogId);
  }

  const response = await fetch(`/api/notes?catalog_id=${encodeURIComponent(catalogId)}`, {
    credentials: "same-origin",
    headers: {Accept: "application/json"},
    signal,
  });
  if (!response.ok) {
    throw await notesHttpError(response, "Evaluation notes request failed");
  }
  const payload: unknown = await response.json();
  if (!isEvaluationNotesResponse(payload) || payload.catalog_id !== catalogId) {
    throw new NotesError("Evaluation notes response is invalid");
  }
  return payload;
}

export async function saveEvaluationNote(
  input: SaveEvaluationNoteInput,
  signal?: AbortSignal,
): Promise<EvaluationNotesResponse> {
  if (import.meta.env.DEV && import.meta.env.VITE_USE_WORKER !== "true") {
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const current = demoNotes.get(input.catalogId) ?? {revision: null, evaluations: {}};
    const evaluations = {...current.evaluations};
    if (isEmptyEvaluationEntry(input.evaluation)) delete evaluations[input.evaluationItemId];
    else evaluations[input.evaluationItemId] = input.evaluation;
    demoRevision += 1;
    demoNotes.set(input.catalogId, {
      revision: `dev-preview-${demoRevision}`,
      evaluations,
    });
    return demoNotesResponse(input.catalogId);
  }

  const response = await fetch("/api/notes", {
    method: "PUT",
    credentials: "same-origin",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      catalog_id: input.catalogId,
      evaluation_item_id: input.evaluationItemId,
      evaluation: input.evaluation,
      revision: input.revision,
    }),
    signal,
  });
  if (!response.ok) {
    throw await notesHttpError(response, "Evaluation note save failed");
  }
  const payload: unknown = await response.json();
  if (!isEvaluationNotesResponse(payload) || payload.catalog_id !== input.catalogId) {
    throw new NotesError("Evaluation note response is invalid");
  }
  return payload;
}
