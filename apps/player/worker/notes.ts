import type {PlayerCatalog} from "../shared/contracts";
import {
  EVALUATION_NOTES_RESPONSE_SCHEMA_VERSION,
  EVALUATION_NOTES_SCHEMA_VERSION,
  MAX_EVALUATIONS,
  emptyEvaluationEntry,
  isCatalogId,
  isEmptyEvaluationEntry,
  isEvaluationEntry,
  isEvaluationNotesDocument,
  isLegacyEvaluationNotesDocument,
  isNotesRevision,
  isSaveEvaluationNoteRequest,
  type EvaluationEntry,
  type EvaluationLanguage,
  type EvaluationNotesDocument,
  type EvaluationNotesResponse,
} from "../shared/notes";
import {readCurrentCatalog} from "./catalog";
import type {Env} from "./env";

const MAX_NOTES_OBJECT_BYTES = 1024 * 1024;
const MAX_SAVE_REQUEST_BYTES = 20 * 1024;

interface StoredNotes {
  document: EvaluationNotesDocument;
  etag: string;
}

function notesObjectKey(catalogId: string): string {
  return `notes/${catalogId}.json`;
}

function responseHeaders(): HeadersInit {
  return {
    "Cache-Control": "private, no-store",
    "Content-Type": "application/json; charset=utf-8",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
  };
}

function jsonResponse(payload: unknown, status = 200): Response {
  return Response.json(payload, {status, headers: responseHeaders()});
}

function errorResponse(error: string, status: number, allow?: string): Response {
  const headers = new Headers(responseHeaders());
  if (allow) headers.set("Allow", allow);
  return Response.json({error}, {status, headers});
}

function evaluationItemIds(catalog: PlayerCatalog): Set<string> {
  return new Set(catalog.artifacts.map((artifact) => artifact.evaluation_item_id));
}

function evaluationLanguages(
  catalog: PlayerCatalog,
): Map<string, EvaluationLanguage> {
  return new Map(
    catalog.artifacts.map((artifact) => [
      artifact.evaluation_item_id,
      artifact.language,
    ]),
  );
}

function migrateLegacyNotes(notes: Record<string, string>): Record<string, EvaluationEntry> {
  return Object.fromEntries(
    Object.entries(notes).map(([evaluationItemId, note]) => {
      const evaluation = emptyEvaluationEntry();
      evaluation.note = note;
      return [evaluationItemId, evaluation];
    }),
  );
}

function notesResponse(
  catalogId: string,
  revision: string | null,
  evaluations: Record<string, EvaluationEntry>,
): EvaluationNotesResponse {
  return {
    schema_version: EVALUATION_NOTES_RESPONSE_SCHEMA_VERSION,
    catalog_id: catalogId,
    revision,
    evaluations,
  };
}

async function readStoredNotes(
  env: Env,
  catalog: PlayerCatalog,
): Promise<StoredNotes | null | undefined> {
  const object = await env.PRIVATE_AUDIO.get(notesObjectKey(catalog.catalog_id));
  if (!object) return null;
  if (
    object.size > MAX_NOTES_OBJECT_BYTES ||
    !isNotesRevision(object.etag) ||
    object.etag === null
  ) {
    return undefined;
  }

  try {
    const payload: unknown = JSON.parse(await object.text());
    const languages = evaluationLanguages(catalog);
    if (isEvaluationNotesDocument(payload, languages)) {
      if (payload.catalog_id !== catalog.catalog_id) return undefined;
      return {document: payload, etag: object.etag};
    }
    if (isLegacyEvaluationNotesDocument(payload, evaluationItemIds(catalog))) {
      if (payload.catalog_id !== catalog.catalog_id) return undefined;
      return {
        document: {
          schema_version: EVALUATION_NOTES_SCHEMA_VERSION,
          catalog_id: payload.catalog_id,
          evaluations: migrateLegacyNotes(payload.notes),
        },
        etag: object.etag,
      };
    }
    return undefined;
  } catch {
    return undefined;
  }
}

function requestedCatalogId(url: URL): string | null {
  const entries = [...url.searchParams.entries()];
  if (
    entries.length !== 1 ||
    entries[0][0] !== "catalog_id" ||
    !isCatalogId(entries[0][1])
  ) {
    return null;
  }
  return entries[0][1];
}

async function serveGet(request: Request, env: Env): Promise<Response> {
  const requestedId = requestedCatalogId(new URL(request.url));
  if (!requestedId) return errorResponse("invalid_request", 400);

  const catalog = await readCurrentCatalog(env);
  if (!catalog) return errorResponse("notes_unavailable", 503);
  if (catalog.catalog_id !== requestedId) {
    return errorResponse("catalog_changed", 409);
  }

  const stored = await readStoredNotes(env, catalog);
  if (stored === undefined) return errorResponse("notes_unavailable", 503);
  return jsonResponse(
    notesResponse(
      catalog.catalog_id,
      stored?.etag ?? null,
      stored?.document.evaluations ?? {},
    ),
  );
}

function hasSafeMutationOrigin(request: Request): boolean {
  const url = new URL(request.url);
  const origin = request.headers.get("Origin");
  const fetchSite = request.headers.get("Sec-Fetch-Site");
  return (
    origin === url.origin &&
    (fetchSite === null || fetchSite.toLowerCase() === "same-origin")
  );
}

function hasJsonContentType(request: Request): boolean {
  const contentType = request.headers.get("Content-Type") ?? "";
  return contentType.split(";", 1)[0].trim().toLowerCase() === "application/json";
}

async function readSaveRequest(request: Request): Promise<unknown> {
  const declaredLength = request.headers.get("Content-Length");
  if (declaredLength !== null) {
    const parsedLength = Number(declaredLength);
    if (!Number.isSafeInteger(parsedLength) || parsedLength < 0) {
      throw new Error("invalid_length");
    }
    if (parsedLength > MAX_SAVE_REQUEST_BYTES) throw new RangeError("too_large");
  }

  const body = await request.arrayBuffer();
  if (body.byteLength > MAX_SAVE_REQUEST_BYTES) throw new RangeError("too_large");
  try {
    const text = new TextDecoder("utf-8", {
      fatal: true,
      ignoreBOM: false,
    }).decode(body);
    return JSON.parse(text) as unknown;
  } catch (error) {
    throw new Error("invalid_json", {cause: error});
  }
}

async function servePut(request: Request, env: Env): Promise<Response> {
  if (!hasSafeMutationOrigin(request)) return errorResponse("forbidden", 403);
  if (!hasJsonContentType(request)) {
    return errorResponse("unsupported_media_type", 415);
  }

  let payload: unknown;
  try {
    payload = await readSaveRequest(request);
  } catch (error) {
    if (error instanceof RangeError) return errorResponse("request_too_large", 413);
    return errorResponse("invalid_request", 400);
  }
  if (!isSaveEvaluationNoteRequest(payload)) {
    return errorResponse("invalid_request", 400);
  }

  const catalog = await readCurrentCatalog(env);
  if (!catalog) return errorResponse("notes_unavailable", 503);
  if (catalog.catalog_id !== payload.catalog_id) {
    return errorResponse("catalog_changed", 409);
  }
  const allowedIds = evaluationItemIds(catalog);
  if (!allowedIds.has(payload.evaluation_item_id)) {
    return errorResponse("invalid_request", 400);
  }
  const language = evaluationLanguages(catalog).get(payload.evaluation_item_id);
  if (!language || !isEvaluationEntry(payload.evaluation, language)) {
    return errorResponse("invalid_request", 400);
  }

  const stored = await readStoredNotes(env, catalog);
  if (stored === undefined) return errorResponse("notes_unavailable", 503);
  if (
    (stored === null && payload.revision !== null) ||
    (stored !== null && payload.revision !== stored.etag)
  ) {
    return errorResponse("notes_changed", 409);
  }

  const evaluations = {...(stored?.document.evaluations ?? {})};
  if (isEmptyEvaluationEntry(payload.evaluation)) {
    delete evaluations[payload.evaluation_item_id];
  } else {
    evaluations[payload.evaluation_item_id] = payload.evaluation;
  }
  if (Object.keys(evaluations).length > MAX_EVALUATIONS) {
    return errorResponse("notes_too_large", 413);
  }
  const document: EvaluationNotesDocument = {
    schema_version: EVALUATION_NOTES_SCHEMA_VERSION,
    catalog_id: catalog.catalog_id,
    evaluations,
  };
  const serialized = JSON.stringify(document);
  if (new TextEncoder().encode(serialized).byteLength > MAX_NOTES_OBJECT_BYTES) {
    return errorResponse("notes_too_large", 413);
  }

  const result = await env.PRIVATE_AUDIO.put(
    notesObjectKey(catalog.catalog_id),
    serialized,
    {
      onlyIf: stored
        ? {etagMatches: stored.etag}
        : {etagDoesNotMatch: "*"},
      httpMetadata: {
        contentType: "application/json; charset=utf-8",
        cacheControl: "private, no-store",
      },
    },
  );
  if (!result) return errorResponse("notes_changed", 409);
  if (!isNotesRevision(result.etag) || result.etag === null) {
    return errorResponse("notes_unavailable", 503);
  }
  return jsonResponse(notesResponse(catalog.catalog_id, result.etag, evaluations));
}

export async function serveNotes(request: Request, env: Env): Promise<Response> {
  try {
    if (request.method === "GET") return await serveGet(request, env);
    if (request.method === "PUT") return await servePut(request, env);
    return errorResponse("method_not_allowed", 405, "GET, PUT");
  } catch {
    return errorResponse("notes_unavailable", 503);
  }
}
