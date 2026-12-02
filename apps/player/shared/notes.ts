export const LEGACY_EVALUATION_NOTES_SCHEMA_VERSION =
  "t07-evaluation-notes.v1" as const;
export const EVALUATION_NOTES_SCHEMA_VERSION =
  "t07-evaluation-notes.v2" as const;
export const EVALUATION_NOTES_RESPONSE_SCHEMA_VERSION =
  "t07-evaluation-notes-response.v2" as const;
export const MAX_NOTE_CODE_POINTS = 4_000;
export const MAX_NOTE_UTF8_BYTES = 16_384;
export const MAX_EVALUATIONS = 10_000;
// Kept as an alias for callers that still describe the collection as notes.
export const MAX_NOTES = MAX_EVALUATIONS;

export const EVALUATION_DECISIONS = ["good", "hold", "drop"] as const;
export const COMMON_EVALUATION_ISSUE_TAGS = [
  "pitch_high",
  "pitch_low",
  "ending_slurred",
  "intonation_stiff",
  "pace_fast",
  "pace_slow",
  "tone_unstable",
  "audio_cutoff",
] as const;
export const ENGLISH_EVALUATION_ISSUE_TAGS = [
  "english_konglish",
  "english_stress",
  "english_pronunciation",
] as const;
export const KOREAN_EVALUATION_ISSUE_TAGS = [
  "korean_articulation",
  "korean_final_consonant",
] as const;
export const EVALUATION_ISSUE_TAGS = [
  ...COMMON_EVALUATION_ISSUE_TAGS,
  ...ENGLISH_EVALUATION_ISSUE_TAGS,
  ...KOREAN_EVALUATION_ISSUE_TAGS,
] as const;
export const MAX_ISSUE_TAGS = EVALUATION_ISSUE_TAGS.length;

export type EvaluationDecision =
  | (typeof EVALUATION_DECISIONS)[number]
  | null;
export type EvaluationRating = 1 | 2 | 3 | 4 | 5;
export type EvaluationIssueTag = (typeof EVALUATION_ISSUE_TAGS)[number];
export type EvaluationLanguage = "ko-KR" | "en-US";

export interface EvaluationRatings {
  overall: EvaluationRating | null;
  speaker_similarity: EvaluationRating | null;
  pronunciation_fluency: EvaluationRating | null;
  tone_stability: EvaluationRating | null;
}

export interface EvaluationEntry {
  decision: EvaluationDecision;
  ratings: EvaluationRatings;
  issue_tags: EvaluationIssueTag[];
  note: string;
}

export const EMPTY_EVALUATION_ENTRY = {
  decision: null,
  ratings: {
    overall: null,
    speaker_similarity: null,
    pronunciation_fluency: null,
    tone_stability: null,
  },
  issue_tags: [],
  note: "",
} as const satisfies EvaluationEntry;

export function emptyEvaluationEntry(): EvaluationEntry {
  return {
    decision: null,
    ratings: {
      overall: null,
      speaker_similarity: null,
      pronunciation_fluency: null,
      tone_stability: null,
    },
    issue_tags: [],
    note: "",
  };
}

export interface LegacyEvaluationNotesDocument {
  schema_version: typeof LEGACY_EVALUATION_NOTES_SCHEMA_VERSION;
  catalog_id: string;
  notes: Record<string, string>;
}

export interface EvaluationNotesDocument {
  schema_version: typeof EVALUATION_NOTES_SCHEMA_VERSION;
  catalog_id: string;
  evaluations: Record<string, EvaluationEntry>;
}

export interface EvaluationNotesResponse {
  schema_version: typeof EVALUATION_NOTES_RESPONSE_SCHEMA_VERSION;
  catalog_id: string;
  revision: string | null;
  evaluations: Record<string, EvaluationEntry>;
}

export interface SaveEvaluationNoteRequest {
  catalog_id: string;
  evaluation_item_id: string;
  evaluation: EvaluationEntry;
  revision: string | null;
}

const CATALOG_ID_PATTERN = /^cat_[0-9a-f]{32}$/;
const EVALUATION_ITEM_ID_PATTERN = /^eval_[0-9a-f]{32}$/;
const REVISION_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const FORBIDDEN_NOTE_CODE_POINT_PATTERN =
  /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F\u202A-\u202E\u2066-\u2069\uD800-\uDFFF]/u;
const EVALUATION_DECISION_SET = new Set<unknown>(EVALUATION_DECISIONS);
const EVALUATION_ISSUE_TAG_SET = new Set<unknown>(EVALUATION_ISSUE_TAGS);
const COMMON_ISSUE_TAG_SET = new Set<unknown>(COMMON_EVALUATION_ISSUE_TAGS);
const ENGLISH_ISSUE_TAG_SET = new Set<unknown>(ENGLISH_EVALUATION_ISSUE_TAGS);
const KOREAN_ISSUE_TAG_SET = new Set<unknown>(KOREAN_EVALUATION_ISSUE_TAGS);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasExactKeys(value: Record<string, unknown>, keys: readonly string[]): boolean {
  const actual = Object.keys(value);
  return actual.length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

function utf8ByteLength(value: string): number {
  return new TextEncoder().encode(value).byteLength;
}

export function isCatalogId(value: unknown): value is string {
  return typeof value === "string" && CATALOG_ID_PATTERN.test(value);
}

export function isEvaluationItemId(value: unknown): value is string {
  return typeof value === "string" && EVALUATION_ITEM_ID_PATTERN.test(value);
}

export function isNotesRevision(value: unknown): value is string | null {
  return value === null || (typeof value === "string" && REVISION_PATTERN.test(value));
}

export function isValidNoteText(value: unknown, allowEmpty = true): value is string {
  if (typeof value !== "string" || (!allowEmpty && value.length === 0)) return false;
  let codePoints = 0;
  for (const _character of value) {
    codePoints += 1;
    if (codePoints > MAX_NOTE_CODE_POINTS) return false;
  }
  return (
    utf8ByteLength(value) <= MAX_NOTE_UTF8_BYTES &&
    !FORBIDDEN_NOTE_CODE_POINT_PATTERN.test(value)
  );
}

function isEvaluationRating(value: unknown): value is EvaluationRating {
  return typeof value === "number" && Number.isInteger(value) && value >= 1 && value <= 5;
}

function isNullableEvaluationRating(
  value: unknown,
): value is EvaluationRating | null {
  return value === null || isEvaluationRating(value);
}

function isEvaluationRatings(value: unknown): value is EvaluationRatings {
  if (
    !isRecord(value) ||
    !hasExactKeys(value, [
      "overall",
      "speaker_similarity",
      "pronunciation_fluency",
      "tone_stability",
    ])
  ) {
    return false;
  }
  return (
    isNullableEvaluationRating(value.overall) &&
    isNullableEvaluationRating(value.speaker_similarity) &&
    isNullableEvaluationRating(value.pronunciation_fluency) &&
    isNullableEvaluationRating(value.tone_stability)
  );
}

function isAllowedIssueTagForLanguage(
  tag: unknown,
  language?: EvaluationLanguage,
): tag is EvaluationIssueTag {
  if (!EVALUATION_ISSUE_TAG_SET.has(tag)) return false;
  if (!language || COMMON_ISSUE_TAG_SET.has(tag)) return true;
  if (language === "en-US") return ENGLISH_ISSUE_TAG_SET.has(tag);
  return KOREAN_ISSUE_TAG_SET.has(tag);
}

function isIssueTags(
  value: unknown,
  language?: EvaluationLanguage,
): value is EvaluationIssueTag[] {
  if (!Array.isArray(value) || value.length > MAX_ISSUE_TAGS) return false;
  const unique = new Set<unknown>();
  for (const tag of value) {
    if (!isAllowedIssueTagForLanguage(tag, language) || unique.has(tag)) return false;
    unique.add(tag);
  }
  return true;
}

export function isEvaluationEntry(
  value: unknown,
  language?: EvaluationLanguage,
): value is EvaluationEntry {
  if (
    !isRecord(value) ||
    !hasExactKeys(value, ["decision", "ratings", "issue_tags", "note"])
  ) {
    return false;
  }
  return (
    (value.decision === null || EVALUATION_DECISION_SET.has(value.decision)) &&
    isEvaluationRatings(value.ratings) &&
    isIssueTags(value.issue_tags, language) &&
    isValidNoteText(value.note)
  );
}

export function isEmptyEvaluationEntry(value: EvaluationEntry): boolean {
  return (
    value.decision === null &&
    value.ratings.overall === null &&
    value.ratings.speaker_similarity === null &&
    value.ratings.pronunciation_fluency === null &&
    value.ratings.tone_stability === null &&
    value.issue_tags.length === 0 &&
    value.note.length === 0
  );
}

export function isCompleteEvaluationEntry(value: EvaluationEntry): boolean {
  return (
    value.decision !== null &&
    value.ratings.overall !== null &&
    value.ratings.speaker_similarity !== null &&
    value.ratings.pronunciation_fluency !== null &&
    value.ratings.tone_stability !== null
  );
}

function isLegacyNotesMap(
  value: unknown,
  allowedEvaluationItemIds?: ReadonlySet<string>,
): value is Record<string, string> {
  if (!isRecord(value)) return false;
  const entries = Object.entries(value);
  if (entries.length > MAX_EVALUATIONS) return false;
  return entries.every(
    ([evaluationItemId, note]) =>
      isEvaluationItemId(evaluationItemId) &&
      (!allowedEvaluationItemIds || allowedEvaluationItemIds.has(evaluationItemId)) &&
      isValidNoteText(note, false),
  );
}

function isEvaluationsMap(
  value: unknown,
  allowedEvaluationLanguages?: ReadonlyMap<string, EvaluationLanguage>,
  allowEmptyEntries = false,
): value is Record<string, EvaluationEntry> {
  if (!isRecord(value)) return false;
  const entries = Object.entries(value);
  if (entries.length > MAX_EVALUATIONS) return false;
  return entries.every(([evaluationItemId, evaluation]) => {
    if (!isEvaluationItemId(evaluationItemId)) return false;
    const language = allowedEvaluationLanguages?.get(evaluationItemId);
    if (allowedEvaluationLanguages && !language) return false;
    return (
      isEvaluationEntry(evaluation, language) &&
      (allowEmptyEntries || !isEmptyEvaluationEntry(evaluation))
    );
  });
}

export function isLegacyEvaluationNotesDocument(
  value: unknown,
  allowedEvaluationItemIds?: ReadonlySet<string>,
): value is LegacyEvaluationNotesDocument {
  if (
    !isRecord(value) ||
    !hasExactKeys(value, ["schema_version", "catalog_id", "notes"])
  ) {
    return false;
  }
  return (
    value.schema_version === LEGACY_EVALUATION_NOTES_SCHEMA_VERSION &&
    isCatalogId(value.catalog_id) &&
    isLegacyNotesMap(value.notes, allowedEvaluationItemIds)
  );
}

export function isEvaluationNotesDocument(
  value: unknown,
  allowedEvaluationLanguages?: ReadonlyMap<string, EvaluationLanguage>,
): value is EvaluationNotesDocument {
  if (
    !isRecord(value) ||
    !hasExactKeys(value, ["schema_version", "catalog_id", "evaluations"])
  ) {
    return false;
  }
  return (
    value.schema_version === EVALUATION_NOTES_SCHEMA_VERSION &&
    isCatalogId(value.catalog_id) &&
    isEvaluationsMap(value.evaluations, allowedEvaluationLanguages)
  );
}

export function isEvaluationNotesResponse(
  value: unknown,
): value is EvaluationNotesResponse {
  if (
    !isRecord(value) ||
    !hasExactKeys(value, ["schema_version", "catalog_id", "revision", "evaluations"])
  ) {
    return false;
  }
  return (
    value.schema_version === EVALUATION_NOTES_RESPONSE_SCHEMA_VERSION &&
    isCatalogId(value.catalog_id) &&
    isNotesRevision(value.revision) &&
    isEvaluationsMap(value.evaluations)
  );
}

export function isSaveEvaluationNoteRequest(
  value: unknown,
): value is SaveEvaluationNoteRequest {
  if (
    !isRecord(value) ||
    !hasExactKeys(value, [
      "catalog_id",
      "evaluation_item_id",
      "evaluation",
      "revision",
    ])
  ) {
    return false;
  }
  return (
    isCatalogId(value.catalog_id) &&
    isEvaluationItemId(value.evaluation_item_id) &&
    isEvaluationEntry(value.evaluation) &&
    isNotesRevision(value.revision)
  );
}
