// @vitest-environment node

import {spawnSync} from "node:child_process";
import {
  chmodSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";

import publicFixture from "../../../fixtures/public/t07-player-catalog.public.json";
import {afterEach, describe, expect, it} from "vitest";

import {isPlayerCatalog} from "../shared/contracts";
import {emptyEvaluationEntry} from "../shared/notes";
import {
  createCatalogPublishPlan,
  sha256Hex,
  stableJson,
} from "./catalog-publish-core.mjs";

const CURRENT_CATALOG_ID = publicFixture.catalog_id;
const NEXT_CATALOG_ID = "cat_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const EVALUATION_ITEM_IDS = [
  ...new Set(
    publicFixture.artifacts.map((artifact) => artifact.evaluation_item_id),
  ),
];

function jsonBytes(value: unknown): Uint8Array {
  return new TextEncoder().encode(JSON.stringify(value));
}

function nextCatalog(keepIds = new Set(EVALUATION_ITEM_IDS)) {
  const catalog = structuredClone(publicFixture);
  catalog.catalog_id = NEXT_CATALOG_ID;
  catalog.artifacts = catalog.artifacts.filter((artifact) =>
    keepIds.has(artifact.evaluation_item_id),
  );
  if (!isPlayerCatalog(catalog)) throw new Error("test catalog is invalid");
  return catalog;
}

function legacyNotes(notes = Object.fromEntries(
  EVALUATION_ITEM_IDS.map((evaluationItemId, index) => [
    evaluationItemId,
    `public-safe evaluation ${index + 1}`,
  ]),
)) {
  return {
    schema_version: "t07-evaluation-notes.v1",
    catalog_id: CURRENT_CATALOG_ID,
    notes,
  };
}

function structuredNotes() {
  const korean = emptyEvaluationEntry();
  korean.decision = "good";
  korean.ratings.overall = 4;
  korean.issue_tags = ["korean_articulation"];
  korean.note = "public-safe structured evaluation";
  const english = emptyEvaluationEntry();
  english.decision = "hold";
  english.ratings.pronunciation_fluency = 3;
  english.issue_tags = ["english_konglish"];
  return {
    schema_version: "t07-evaluation-notes.v2",
    catalog_id: CURRENT_CATALOG_ID,
    evaluations: {
      [EVALUATION_ITEM_IDS[0]]: korean,
      [EVALUATION_ITEM_IDS[2]]: english,
    },
  };
}

function planInputs(overrides: Record<string, unknown> = {}) {
  const backup = jsonBytes(legacyNotes());
  return {
    currentCatalogBytes: jsonBytes(publicFixture),
    nextCatalogBytes: jsonBytes(nextCatalog()),
    sourceNotesBytes: backup,
    v1BackupBytes: backup,
    ...overrides,
  };
}

describe("catalog publish planning", () => {
  it("normalizes v1 and carries only the exact evaluation ID intersection", () => {
    const keepId = EVALUATION_ITEM_IDS[0];
    const source = legacyNotes();
    const sourceBytes = jsonBytes(source);
    const planned = createCatalogPublishPlan(
      planInputs({
        nextCatalogBytes: jsonBytes(nextCatalog(new Set([keepId]))),
        sourceNotesBytes: sourceBytes,
        v1BackupBytes: sourceBytes,
      }),
    );

    expect(planned.report.local_gates_passed).toBe(true);
    expect(planned.report.remote_publish_ready).toBe(false);
    expect(planned.report.migration).toMatchObject({
      exact_evaluation_item_id_only: true,
      catalog_intersection_count: 1,
      carried_count: 1,
      dropped_count: 2,
      carried_evaluation_item_ids: [keepId],
      dropped_evaluation_item_ids: EVALUATION_ITEM_IDS.slice(1).sort(),
    });
    expect(JSON.parse(new TextDecoder().decode(planned.destinationNotesBytes))).toEqual({
      schema_version: "t07-evaluation-notes.v2",
      catalog_id: NEXT_CATALOG_ID,
      evaluations: {
        [keepId]: {
          decision: null,
          ratings: {
            overall: null,
            speaker_similarity: null,
            pronunciation_fluency: null,
            tone_stability: null,
          },
          issue_tags: [],
          note: source.notes[keepId],
        },
      },
    });
  });

  it("separates v1 backup schema validity from v2 provenance", () => {
    const backupBytes = jsonBytes(legacyNotes());
    const planned = createCatalogPublishPlan(
      planInputs({sourceNotesBytes: jsonBytes(structuredNotes())}),
    );

    expect(planned.report.gates.v1_backup_schema_valid).toBe(true);
    expect(planned.report.gates.v1_backup_provenance_verified).toBe(false);
    expect(planned.report.local_gates_passed).toBe(false);

    const verified = createCatalogPublishPlan(
      planInputs({
        sourceNotesBytes: jsonBytes(structuredNotes()),
        expectedV1BackupSha256: sha256Hex(backupBytes),
      }),
    );
    const destination = JSON.parse(
      new TextDecoder().decode(verified.destinationNotesBytes),
    );

    expect(verified.report.source.notes_schema_version).toBe(
      "t07-evaluation-notes.v2",
    );
    expect(verified.report.gates.v1_backup_schema_valid).toBe(true);
    expect(verified.report.gates.v1_backup_provenance_verified).toBe(true);
    expect(verified.report.local_gates_passed).toBe(true);
    expect(destination.evaluations).toEqual(structuredNotes().evaluations);
  });

  it("keeps dry-run usable but not locally ready when the v1 backup is absent", () => {
    const planned = createCatalogPublishPlan(
      planInputs({v1BackupBytes: undefined}),
    );

    expect(planned.report.dry_run).toBe(true);
    expect(planned.report.local_gates_passed).toBe(false);
    expect(planned.report.gates.v1_backup_schema_valid).toBe(false);
    expect(planned.report.gates.v1_backup_provenance_verified).toBe(false);
  });

  it("fails closed for invalid catalogs, notes, backup bytes, and reused identities", () => {
    const invalidCatalog = structuredClone(publicFixture) as typeof publicFixture & {
      private_audio_url?: string;
    };
    invalidCatalog.private_audio_url = "https://private.invalid/audio";
    expect(() =>
      createCatalogPublishPlan(
        planInputs({nextCatalogBytes: jsonBytes(invalidCatalog)}),
      ),
    ).toThrowError(expect.objectContaining({code: "next_catalog_invalid"}));

    const invalidStructured = structuredNotes();
    invalidStructured.evaluations[EVALUATION_ITEM_IDS[0]].issue_tags = [
      "english_pronunciation",
    ];
    expect(() =>
      createCatalogPublishPlan(
        planInputs({sourceNotesBytes: jsonBytes(invalidStructured)}),
      ),
    ).toThrowError(expect.objectContaining({code: "source_notes_invalid"}));

    expect(() =>
      createCatalogPublishPlan(
        planInputs({v1BackupBytes: jsonBytes(legacyNotes({}))}),
      ),
    ).toThrowError(expect.objectContaining({code: "v1_backup_not_exact_source"}));

    expect(() =>
      createCatalogPublishPlan(
        planInputs({
          sourceNotesBytes: jsonBytes(structuredNotes()),
          expectedV1BackupSha256: "f".repeat(64),
        }),
      ),
    ).toThrowError(expect.objectContaining({code: "v1_backup_sha256_mismatch"}));
    expect(() =>
      createCatalogPublishPlan(
        planInputs({
          sourceNotesBytes: jsonBytes(structuredNotes()),
          expectedV1BackupSha256: "not-a-sha256",
        }),
      ),
    ).toThrowError(
      expect.objectContaining({code: "expected_v1_backup_sha256_invalid"}),
    );

    const changedIdentity = nextCatalog();
    for (const artifact of changedIdentity.artifacts) {
      if (artifact.evaluation_item_id === EVALUATION_ITEM_IDS[0]) {
        artifact.text.content = "A different public-safe prompt.";
      }
    }
    expect(isPlayerCatalog(changedIdentity)).toBe(true);
    expect(() =>
      createCatalogPublishPlan(
        planInputs({nextCatalogBytes: jsonBytes(changedIdentity)}),
      ),
    ).toThrowError(
      expect.objectContaining({code: "shared_evaluation_identity_changed"}),
    );
  });

  it("refuses to carry evaluations when the candidate set or audio changes", () => {
    const evaluationItemId = EVALUATION_ITEM_IDS[0];
    const removedCandidate = nextCatalog();
    removedCandidate.artifacts = removedCandidate.artifacts.filter(
      (artifact) =>
        artifact.evaluation_item_id !== evaluationItemId ||
        artifact.variant !== "fine_tuned",
    );

    const changedCheckpoint = nextCatalog();
    for (const artifact of changedCheckpoint.artifacts) {
      if (artifact.variant === "fine_tuned") {
        artifact.checkpoint = {
          ...artifact.checkpoint,
          checkpoint_id: "ckp_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
          display_name: "public-safe replacement checkpoint",
          training_step: 2600,
        };
      }
    }

    const changedAudio = nextCatalog();
    const changedAudioCandidate = changedAudio.artifacts.find(
      (artifact) =>
        artifact.evaluation_item_id === evaluationItemId &&
        artifact.variant === "fine_tuned",
    );
    if (!changedAudioCandidate) throw new Error("missing test candidate");
    changedAudioCandidate.generated_audio = {
      ...changedAudioCandidate.generated_audio,
      object_id: "obj_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      sha256: "a".repeat(64),
    };
    changedAudioCandidate.playback_audio = {
      ...changedAudioCandidate.playback_audio,
      object_id: "obj_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      sha256: "a".repeat(64),
      source_audio_sha256: "a".repeat(64),
    };

    const addedCandidate = nextCatalog();
    const sourceCandidates = addedCandidate.artifacts.filter(
      (artifact) => artifact.evaluation_item_id === evaluationItemId,
    );
    if (sourceCandidates.length !== 2) {
      throw new Error("missing source test candidates");
    }
    for (const [index, sourceCandidate] of sourceCandidates.entries()) {
      const digit = index === 0 ? "b" : "c";
      const extraCandidate = structuredClone(sourceCandidate);
      extraCandidate.artifact_id = `syn_${digit.repeat(32)}`;
      extraCandidate.run_id = `run_${digit.repeat(32)}`;
      extraCandidate.model = {
        model_id: "mdl_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        family: "public_safe_comparison",
        display_name: "Public-safe comparison",
      };
      extraCandidate.checkpoint = {
        ...extraCandidate.checkpoint,
        checkpoint_id: `ckp_${digit.repeat(32)}`,
      };
      extraCandidate.settings = {
        ...extraCandidate.settings,
        config_id: `cfg_${digit.repeat(32)}`,
        config_sha256: digit.repeat(64),
      };
      extraCandidate.generated_audio = {
        ...extraCandidate.generated_audio,
        object_id: `obj_${digit.repeat(32)}`,
        sha256: digit.repeat(64),
      };
      extraCandidate.playback_audio = {
        ...extraCandidate.playback_audio,
        object_id: `obj_${digit.repeat(32)}`,
        sha256: digit.repeat(64),
        source_audio_sha256: digit.repeat(64),
      };
      addedCandidate.artifacts.push(extraCandidate);
    }

    for (const [label, catalog] of [
      ["removed candidate", removedCandidate],
      ["changed checkpoint", changedCheckpoint],
      ["changed audio", changedAudio],
      ["added candidate", addedCandidate],
    ]) {
      expect(isPlayerCatalog(catalog), label).toBe(true);
      expect(() =>
        createCatalogPublishPlan(
          planInputs({nextCatalogBytes: jsonBytes(catalog)}),
        ),
      ).toThrowError(
        expect.objectContaining({code: "shared_evaluation_identity_changed"}),
      );
    }
  });

  it("emits a deterministic safe report without note-derived hashes or values", () => {
    const first = createCatalogPublishPlan(planInputs());
    const second = createCatalogPublishPlan(planInputs());
    const changedNotes = legacyNotes();
    changedNotes.notes[EVALUATION_ITEM_IDS[0]] = "different low-entropy choice";
    const changedNotesBytes = jsonBytes(changedNotes);
    const differentPrivateArtifact = createCatalogPublishPlan(
      planInputs({
        sourceNotesBytes: changedNotesBytes,
        v1BackupBytes: changedNotesBytes,
      }),
    );
    const safeReport = stableJson(first.report);

    expect(first.report.plan_sha256).toBe(second.report.plan_sha256);
    expect(differentPrivateArtifact.report).toEqual(first.report);
    expect(differentPrivateArtifact.destinationNotesBytes).not.toEqual(
      first.destinationNotesBytes,
    );
    expect(safeReport).not.toContain("public-safe evaluation");
    expect(safeReport).not.toContain("different low-entropy choice");
    expect(safeReport).not.toContain(publicFixture.artifacts[0].text.content);
    expect(safeReport).not.toContain(
      publicFixture.artifacts[0].playback_audio.object_id,
    );
    expect(first.report).toMatchObject({
      publish_status: "blocked",
      remote_publish_ready: false,
      gates: {
        remote_audio_existence_and_sha256_verified: false,
        worker_exclusive_evaluation_drain_enforced: false,
        destination_absence_verified: false,
        remote_conditional_write_adapter_available: false,
      },
    });
    expect(first.report).not.toHaveProperty("operations");
    expect(first.report.source).not.toHaveProperty("notes_sha256");
    expect(first.report.destination).not.toHaveProperty("notes_sha256");
    expect(first.report.gates).not.toHaveProperty("v1_backup_sha256");
    expect(first.report.gates).not.toHaveProperty(
      "expected_v1_backup_sha256",
    );
  });
});

describe("catalog publish CLI", () => {
  const temporaryDirectories: string[] = [];

  afterEach(() => {
    for (const directory of temporaryDirectories.splice(0)) {
      rmSync(directory, {recursive: true, force: true});
    }
  });

  it("defaults to a safe report and creates explicit artifacts without overwrite", () => {
    const directory = mkdtempSync(join(tmpdir(), "catalog-publish-"));
    temporaryDirectories.push(directory);
    const currentPath = join(directory, "current.json");
    const nextPath = join(directory, "next.json");
    const sourcePath = join(directory, "source.json");
    const backupPath = join(directory, "v1-backup.json");
    const notesOutputPath = join(directory, "destination-notes.json");
    const planOutputPath = join(directory, "safe-plan.json");
    writeFileSync(currentPath, jsonBytes(publicFixture), {mode: 0o600});
    writeFileSync(nextPath, jsonBytes(nextCatalog()), {mode: 0o600});
    const backupBytes = jsonBytes(legacyNotes());
    writeFileSync(sourcePath, jsonBytes(structuredNotes()), {mode: 0o600});
    writeFileSync(backupPath, backupBytes, {mode: 0o600});
    const cliPath = new URL("./plan-catalog-publish.mjs", import.meta.url);
    const argumentsList = [
      cliPath.pathname,
      "--current-catalog",
      currentPath,
      "--next-catalog",
      nextPath,
      "--source-notes",
      sourcePath,
      "--v1-backup",
      backupPath,
      "--expected-v1-backup-sha256",
      sha256Hex(backupBytes),
      "--output-notes",
      notesOutputPath,
      "--output-plan",
      planOutputPath,
    ];

    const result = spawnSync(process.execPath, argumentsList, {encoding: "utf8"});
    expect(result.status).toBe(0);
    expect(result.stderr).toBe("");
    expect(JSON.parse(result.stdout)).toMatchObject({
      dry_run: true,
      local_gates_passed: true,
      publish_status: "blocked",
      remote_publish_ready: false,
    });
    expect(result.stdout).not.toContain("public-safe evaluation");
    expect(statSync(notesOutputPath).mode & 0o077).toBe(0);
    expect(statSync(planOutputPath).mode & 0o077).toBe(0);
    expect(JSON.parse(readFileSync(notesOutputPath, "utf8"))).toMatchObject({
      schema_version: "t07-evaluation-notes.v2",
      catalog_id: NEXT_CATALOG_ID,
    });

    const repeated = spawnSync(process.execPath, argumentsList, {encoding: "utf8"});
    expect(repeated.status).toBe(1);
    expect(repeated.stdout).toBe("");
    expect(JSON.parse(repeated.stderr)).toEqual({error: "output_create_failed"});
  });

  it("rejects unsafe input permissions and does not echo private paths", () => {
    const directory = mkdtempSync(join(tmpdir(), "catalog-publish-"));
    temporaryDirectories.push(directory);
    const currentPath = join(directory, "private-current.json");
    const nextPath = join(directory, "next.json");
    const sourcePath = join(directory, "source.json");
    writeFileSync(currentPath, jsonBytes(publicFixture), {mode: 0o644});
    chmodSync(currentPath, 0o644);
    writeFileSync(nextPath, jsonBytes(nextCatalog()), {mode: 0o600});
    writeFileSync(sourcePath, jsonBytes(legacyNotes()), {mode: 0o600});

    const result = spawnSync(
      process.execPath,
      [
        new URL("./plan-catalog-publish.mjs", import.meta.url).pathname,
        "--current-catalog",
        currentPath,
        "--next-catalog",
        nextPath,
        "--source-notes",
        sourcePath,
      ],
      {encoding: "utf8"},
    );

    expect(result.status).toBe(1);
    expect(JSON.parse(result.stderr)).toEqual({
      error: "input_permissions_unsafe",
    });
    expect(result.stderr).not.toContain(currentPath);
    expect(result.stdout).toBe("");
  });

  it("refuses a non-ignored notes artifact inside a Git worktree", () => {
    const directory = mkdtempSync(join(tmpdir(), "catalog-publish-worktree-"));
    temporaryDirectories.push(directory);
    expect(spawnSync("git", ["init", "-q"], {cwd: directory}).status).toBe(0);
    writeFileSync(join(directory, ".gitignore"), "private/\n");
    const currentPath = join(directory, "current.json");
    const nextPath = join(directory, "next.json");
    const sourcePath = join(directory, "source.json");
    const backupPath = join(directory, "backup.json");
    writeFileSync(currentPath, jsonBytes(publicFixture), {mode: 0o600});
    writeFileSync(nextPath, jsonBytes(nextCatalog()), {mode: 0o600});
    writeFileSync(sourcePath, jsonBytes(legacyNotes()), {mode: 0o600});
    writeFileSync(backupPath, jsonBytes(legacyNotes()), {mode: 0o600});
    const cliPath = new URL("./plan-catalog-publish.mjs", import.meta.url).pathname;
    const commonArguments = [
      cliPath,
      "--current-catalog",
      currentPath,
      "--next-catalog",
      nextPath,
      "--source-notes",
      sourcePath,
      "--v1-backup",
      backupPath,
    ];
    const unsafeOutput = join(directory, "migration-notes.json");

    const rejected = spawnSync(
      process.execPath,
      [...commonArguments, "--output-notes", unsafeOutput],
      {encoding: "utf8"},
    );
    expect(rejected.status).toBe(1);
    expect(JSON.parse(rejected.stderr)).toEqual({
      error: "output_notes_not_gitignored",
    });
    expect(() => statSync(unsafeOutput)).toThrow();

    const privateDirectory = join(directory, "private");
    mkdirSync(privateDirectory, {mode: 0o700});
    const ignoredOutput = join(privateDirectory, "migration-notes.json");
    const accepted = spawnSync(
      process.execPath,
      [...commonArguments, "--output-notes", ignoredOutput],
      {encoding: "utf8"},
    );
    expect(accepted.status).toBe(0);
    expect(statSync(ignoredOutput).mode & 0o077).toBe(0);
  });
});
