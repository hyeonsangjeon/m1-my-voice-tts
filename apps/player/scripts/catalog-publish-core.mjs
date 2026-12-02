import {createHash} from "node:crypto";

import {isPlayerCatalog} from "../shared/contracts.ts";
import {
  EVALUATION_NOTES_SCHEMA_VERSION,
  LEGACY_EVALUATION_NOTES_SCHEMA_VERSION,
  emptyEvaluationEntry,
  isEvaluationEntry,
  isEvaluationNotesDocument,
  isLegacyEvaluationNotesDocument,
} from "../shared/notes.ts";

export const CATALOG_MIGRATION_PLAN_SCHEMA_VERSION =
  "t07-catalog-migration-plan.v1";

const MAX_CATALOG_BYTES = 5 * 1024 * 1024;
const MAX_NOTES_BYTES = 1024 * 1024;

export class CatalogPublishError extends Error {
  constructor(code) {
    super(code);
    this.name = "CatalogPublishError";
    this.code = code;
  }
}

function fail(code) {
  throw new CatalogPublishError(code);
}

function asBytes(value, maximumBytes, label) {
  let bytes;
  if (typeof value === "string") bytes = new TextEncoder().encode(value);
  else if (value instanceof Uint8Array) bytes = value;
  else fail(`${label}_bytes_invalid`);
  if (bytes.byteLength === 0 || bytes.byteLength > maximumBytes) {
    fail(`${label}_size_invalid`);
  }
  return bytes;
}

function parseJson(value, maximumBytes, label) {
  const bytes = asBytes(value, maximumBytes, label);
  try {
    const text = new TextDecoder("utf-8", {
      fatal: true,
      ignoreBOM: false,
    }).decode(bytes);
    return {bytes, payload: JSON.parse(text)};
  } catch {
    fail(`${label}_json_invalid`);
  }
}

export function sha256Hex(value) {
  return createHash("sha256").update(value).digest("hex");
}

function sortJsonValue(value) {
  if (Array.isArray(value)) return value.map(sortJsonValue);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.keys(value)
        .sort()
        .map((key) => [key, sortJsonValue(value[key])]),
    );
  }
  return value;
}

export function stableJson(value) {
  return `${JSON.stringify(sortJsonValue(value))}\n`;
}

export function notesObjectKey(catalogId) {
  return `notes/${catalogId}.json`;
}

function evaluationLanguages(catalog) {
  return new Map(
    catalog.artifacts.map((artifact) => [
      artifact.evaluation_item_id,
      artifact.language,
    ]),
  );
}

function evaluationSubjects(catalog) {
  const subjects = new Map();
  for (const artifact of catalog.artifacts) {
    const candidates = subjects.get(artifact.evaluation_item_id) ?? [];
    const {metrics, ...candidate} = artifact;
    candidates.push({
      ...candidate,
      metric_profile: {
        metric_profile_id: metrics.metric_profile_id,
        metric_profile_sha256: metrics.metric_profile_sha256,
      },
    });
    subjects.set(artifact.evaluation_item_id, candidates);
  }
  return new Map(
    [...subjects].map(([evaluationItemId, candidates]) => [
      evaluationItemId,
      candidates.sort((left, right) =>
        stableJson(left).localeCompare(stableJson(right)),
      ),
    ]),
  );
}

function assertSharedEvaluationIdentity(currentCatalog, nextCatalog) {
  const current = evaluationSubjects(currentCatalog);
  const next = evaluationSubjects(nextCatalog);
  for (const [evaluationItemId, currentSubject] of current) {
    const nextSubject = next.get(evaluationItemId);
    if (
      nextSubject &&
      stableJson(currentSubject) !== stableJson(nextSubject)
    ) {
      fail("shared_evaluation_identity_changed");
    }
  }
}

function cloneEvaluation(evaluation) {
  return {
    decision: evaluation.decision,
    ratings: {...evaluation.ratings},
    issue_tags: [...evaluation.issue_tags],
    note: evaluation.note,
  };
}

function normalizeNotes(notesPayload, catalog) {
  const allowedIds = new Set(
    catalog.artifacts.map((artifact) => artifact.evaluation_item_id),
  );
  const languages = evaluationLanguages(catalog);

  if (isEvaluationNotesDocument(notesPayload, languages)) {
    if (notesPayload.catalog_id !== catalog.catalog_id) {
      fail("source_notes_catalog_mismatch");
    }
    return {
      schemaVersion: EVALUATION_NOTES_SCHEMA_VERSION,
      evaluations: Object.fromEntries(
        Object.entries(notesPayload.evaluations).map(
          ([evaluationItemId, evaluation]) => [
            evaluationItemId,
            cloneEvaluation(evaluation),
          ],
        ),
      ),
    };
  }

  if (isLegacyEvaluationNotesDocument(notesPayload, allowedIds)) {
    if (notesPayload.catalog_id !== catalog.catalog_id) {
      fail("source_notes_catalog_mismatch");
    }
    return {
      schemaVersion: LEGACY_EVALUATION_NOTES_SCHEMA_VERSION,
      evaluations: Object.fromEntries(
        Object.entries(notesPayload.notes).map(([evaluationItemId, note]) => {
          const evaluation = emptyEvaluationEntry();
          evaluation.note = note;
          return [evaluationItemId, evaluation];
        }),
      ),
    };
  }

  fail("source_notes_invalid");
}

function bytesEqual(left, right) {
  if (left.byteLength !== right.byteLength) return false;
  return left.every((byte, index) => byte === right[index]);
}

function verifyV1Backup(
  backupValue,
  expectedBackupSha256,
  sourceNotes,
  currentCatalog,
) {
  if (
    expectedBackupSha256 !== undefined &&
    expectedBackupSha256 !== null &&
    !/^[0-9a-f]{64}$/.test(expectedBackupSha256)
  ) {
    fail("expected_v1_backup_sha256_invalid");
  }
  if (backupValue === undefined || backupValue === null) {
    return {
      required: true,
      schemaValid: false,
      provenanceVerified: false,
    };
  }

  const {bytes, payload} = parseJson(
    backupValue,
    MAX_NOTES_BYTES,
    "v1_backup",
  );
  const allowedIds = new Set(
    currentCatalog.artifacts.map((artifact) => artifact.evaluation_item_id),
  );
  if (
    !isLegacyEvaluationNotesDocument(payload, allowedIds) ||
    payload.catalog_id !== currentCatalog.catalog_id
  ) {
    fail("v1_backup_invalid");
  }
  const backupSha256 = sha256Hex(bytes);
  if (expectedBackupSha256 && expectedBackupSha256 !== backupSha256) {
    fail("v1_backup_sha256_mismatch");
  }
  let provenanceVerified = false;
  if (sourceNotes.schemaVersion === LEGACY_EVALUATION_NOTES_SCHEMA_VERSION) {
    if (!bytesEqual(bytes, sourceNotes.bytes)) {
      fail("v1_backup_not_exact_source");
    }
    provenanceVerified = true;
  } else {
    provenanceVerified = expectedBackupSha256 === backupSha256;
  }
  return {
    required: true,
    schemaValid: true,
    provenanceVerified,
  };
}

function sortedDifference(left, right) {
  return [...left].filter((item) => !right.has(item)).sort();
}

function sortedIntersection(left, right) {
  return [...left].filter((item) => right.has(item)).sort();
}

/**
 * Builds a public-safe dry-run report and a separate private destination notes
 * artifact. The report intentionally contains only opaque IDs, counts, catalog
 * hashes, object keys, and gate states. It excludes hashes derived from private
 * note or backup contents because those would be low-entropy guessing oracles.
 */
export function createCatalogPublishPlan({
  currentCatalogBytes,
  nextCatalogBytes,
  sourceNotesBytes,
  v1BackupBytes,
  expectedV1BackupSha256,
}) {
  const currentInput = parseJson(
    currentCatalogBytes,
    MAX_CATALOG_BYTES,
    "current_catalog",
  );
  const nextInput = parseJson(
    nextCatalogBytes,
    MAX_CATALOG_BYTES,
    "next_catalog",
  );
  const notesInput = parseJson(sourceNotesBytes, MAX_NOTES_BYTES, "source_notes");

  if (!isPlayerCatalog(currentInput.payload)) fail("current_catalog_invalid");
  if (!isPlayerCatalog(nextInput.payload)) fail("next_catalog_invalid");
  if (currentInput.payload.catalog_id === nextInput.payload.catalog_id) {
    fail("catalog_id_not_changed");
  }

  assertSharedEvaluationIdentity(currentInput.payload, nextInput.payload);
  const normalized = normalizeNotes(notesInput.payload, currentInput.payload);
  const sourceNotes = {...normalized, bytes: notesInput.bytes};
  const backup = verifyV1Backup(
    v1BackupBytes,
    expectedV1BackupSha256,
    sourceNotes,
    currentInput.payload,
  );

  const currentLanguages = evaluationLanguages(currentInput.payload);
  const nextLanguages = evaluationLanguages(nextInput.payload);
  const currentIds = new Set(currentLanguages.keys());
  const nextIds = new Set(nextLanguages.keys());
  const sourceIds = new Set(Object.keys(normalized.evaluations));
  const carriedIds = sortedIntersection(sourceIds, nextIds);
  const evaluations = {};
  for (const evaluationItemId of carriedIds) {
    const evaluation = normalized.evaluations[evaluationItemId];
    const language = nextLanguages.get(evaluationItemId);
    if (!language || !isEvaluationEntry(evaluation, language)) {
      fail("carried_evaluation_invalid_for_next_catalog");
    }
    evaluations[evaluationItemId] = cloneEvaluation(evaluation);
  }

  const destinationDocument = {
    schema_version: EVALUATION_NOTES_SCHEMA_VERSION,
    catalog_id: nextInput.payload.catalog_id,
    evaluations,
  };
  if (!isEvaluationNotesDocument(destinationDocument, nextLanguages)) {
    fail("destination_notes_invalid");
  }
  const destinationNotesBytes = new TextEncoder().encode(
    stableJson(destinationDocument),
  );
  if (destinationNotesBytes.byteLength > MAX_NOTES_BYTES) {
    fail("destination_notes_size_invalid");
  }

  const currentCatalogHash = sha256Hex(currentInput.bytes);
  const nextCatalogHash = sha256Hex(nextInput.bytes);
  const localGatesPassed = backup.schemaValid && backup.provenanceVerified;
  const baseReport = {
    schema_version: CATALOG_MIGRATION_PLAN_SCHEMA_VERSION,
    dry_run: true,
    local_gates_passed: localGatesPassed,
    publish_status: "blocked",
    remote_publish_ready: false,
    source: {
      catalog_id: currentInput.payload.catalog_id,
      catalog_sha256: currentCatalogHash,
      notes_key: notesObjectKey(currentInput.payload.catalog_id),
      notes_schema_version: normalized.schemaVersion,
      catalog_evaluation_item_count: currentIds.size,
      stored_evaluation_count: sourceIds.size,
    },
    destination: {
      catalog_id: nextInput.payload.catalog_id,
      catalog_sha256: nextCatalogHash,
      notes_key: notesObjectKey(nextInput.payload.catalog_id),
      notes_schema_version: EVALUATION_NOTES_SCHEMA_VERSION,
      catalog_evaluation_item_count: nextIds.size,
      stored_evaluation_count: carriedIds.length,
    },
    migration: {
      exact_evaluation_item_id_only: true,
      catalog_intersection_count: sortedIntersection(currentIds, nextIds).length,
      carried_count: carriedIds.length,
      dropped_count: sortedDifference(sourceIds, nextIds).length,
      destination_without_source_count: sortedDifference(nextIds, sourceIds).length,
      carried_evaluation_item_ids: carriedIds,
      dropped_evaluation_item_ids: sortedDifference(sourceIds, nextIds),
      destination_without_source_evaluation_item_ids: sortedDifference(
        nextIds,
        sourceIds,
      ),
    },
    gates: {
      current_catalog_strictly_validated: true,
      next_catalog_strictly_validated: true,
      source_notes_strictly_validated: true,
      shared_evaluation_identity_unchanged: true,
      v1_backup_required: backup.required,
      v1_backup_schema_valid: backup.schemaValid,
      v1_backup_provenance_verified: backup.provenanceVerified,
      remote_audio_existence_and_sha256_verified: false,
      worker_exclusive_evaluation_drain_enforced: false,
      destination_absence_verified: false,
      remote_conditional_write_adapter_available: false,
    },
    remote_publish_blockers: [
      "remote_audio_existence_and_sha256_unverified",
      "worker_exclusive_evaluation_drain_unavailable",
      "destination_absence_unverified",
      "remote_conditional_write_adapter_unavailable",
    ],
  };
  const report = {
    ...baseReport,
    plan_sha256: sha256Hex(new TextEncoder().encode(stableJson(baseReport))),
  };
  return {
    report,
    destinationNotesBytes,
  };
}
