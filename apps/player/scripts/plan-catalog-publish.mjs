#!/usr/bin/env node

import {constants as fsConstants} from "node:fs";
import {spawnSync} from "node:child_process";
import {lstat, open, realpath} from "node:fs/promises";
import {
  basename,
  dirname,
  isAbsolute,
  join,
  relative,
  resolve,
  sep,
} from "node:path";

import {
  CatalogPublishError,
  createCatalogPublishPlan,
  stableJson,
} from "./catalog-publish-core.mjs";

const VALUE_FLAGS = new Set([
  "--current-catalog",
  "--next-catalog",
  "--source-notes",
  "--v1-backup",
  "--expected-v1-backup-sha256",
  "--output-notes",
  "--output-plan",
]);
const GIT_ENVIRONMENT = {...process.env};
for (const variable of [
  "GIT_COMMON_DIR",
  "GIT_DIR",
  "GIT_INDEX_FILE",
  "GIT_OBJECT_DIRECTORY",
  "GIT_WORK_TREE",
]) {
  delete GIT_ENVIRONMENT[variable];
}

function usage() {
  return [
    "Usage:",
    "  npm --silent run plan:catalog-publish -- \\",
    "    --current-catalog <current.json> \\",
    "    --next-catalog <next.json> \\",
    "    --source-notes <notes.json> \\",
    "    [--v1-backup <backup.json>] \\",
    "    [--expected-v1-backup-sha256 <64-lowercase-hex>] \\",
    "    [--output-notes <new-notes.json>] \\",
    "    [--output-plan <safe-plan.json>]",
    "",
    "Dry-run only. It never reads from or writes to R2.",
  ].join("\n");
}

function parseArguments(argv) {
  if (argv.length === 1 && (argv[0] === "--help" || argv[0] === "-h")) {
    return {help: true};
  }
  const values = new Map();
  for (let index = 0; index < argv.length; index += 2) {
    const flag = argv[index];
    const value = argv[index + 1];
    if (
      !VALUE_FLAGS.has(flag) ||
      typeof value !== "string" ||
      value.length === 0 ||
      value.startsWith("--") ||
      values.has(flag)
    ) {
      throw new CatalogPublishError("arguments_invalid");
    }
    values.set(flag, value);
  }
  for (const flag of [
    "--current-catalog",
    "--next-catalog",
    "--source-notes",
  ]) {
    if (!values.has(flag)) throw new CatalogPublishError("arguments_invalid");
  }
  return {help: false, values};
}

async function readPrivateInput(path) {
  let handle;
  try {
    handle = await open(path, fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW);
    const metadata = await handle.stat();
    if (!metadata.isFile() || (metadata.mode & 0o077) !== 0) {
      throw new CatalogPublishError("input_permissions_unsafe");
    }
    return {
      bytes: new Uint8Array(await handle.readFile()),
      device: metadata.dev,
      inode: metadata.ino,
    };
  } catch (error) {
    if (error instanceof CatalogPublishError) throw error;
    throw new CatalogPublishError("input_unreadable");
  } finally {
    await handle?.close();
  }
}

async function writeNewPrivateFile(path, bytes) {
  let handle;
  try {
    handle = await open(path, "wx", 0o600);
    await handle.writeFile(bytes);
  } catch {
    throw new CatalogPublishError("output_create_failed");
  } finally {
    await handle?.close();
  }
}

async function hasGitMarker(startPath) {
  let candidate = startPath;
  while (true) {
    try {
      await lstat(join(candidate, ".git"));
      return true;
    } catch (error) {
      if (error?.code !== "ENOENT") {
        throw new CatalogPublishError("git_ignore_check_failed");
      }
    }
    const parent = dirname(candidate);
    if (parent === candidate) return false;
    candidate = parent;
  }
}

async function requireIgnoredWorktreeOutput(outputPath) {
  let resolvedParent;
  try {
    resolvedParent = await realpath(dirname(resolve(outputPath)));
  } catch {
    throw new CatalogPublishError("output_parent_unavailable");
  }
  const resolvedOutput = join(resolvedParent, basename(outputPath));
  const worktree = spawnSync(
    "git",
    ["-C", resolvedParent, "rev-parse", "--show-toplevel"],
    {encoding: "utf8", env: GIT_ENVIRONMENT},
  );
  if (worktree.error || worktree.status === null) {
    throw new CatalogPublishError("git_ignore_check_failed");
  }
  if (worktree.status !== 0) {
    if (await hasGitMarker(resolvedParent)) {
      throw new CatalogPublishError("git_ignore_check_failed");
    }
    return;
  }

  let worktreeRoot;
  try {
    worktreeRoot = await realpath(worktree.stdout.trim());
  } catch {
    throw new CatalogPublishError("git_ignore_check_failed");
  }
  const relativeOutput = relative(worktreeRoot, resolvedOutput);
  if (
    relativeOutput.length === 0 ||
    relativeOutput === ".." ||
    relativeOutput.startsWith(`..${sep}`) ||
    isAbsolute(relativeOutput)
  ) {
    throw new CatalogPublishError("git_ignore_check_failed");
  }
  const ignored = spawnSync(
    "git",
    ["-C", worktreeRoot, "check-ignore", "-q", "--no-index", "--", relativeOutput],
    {encoding: "utf8", env: GIT_ENVIRONMENT},
  );
  if (ignored.error || ignored.status === null) {
    throw new CatalogPublishError("git_ignore_check_failed");
  }
  if (ignored.status === 1) {
    throw new CatalogPublishError("output_notes_not_gitignored");
  }
  if (ignored.status !== 0) throw new CatalogPublishError("git_ignore_check_failed");
}

async function main() {
  const parsed = parseArguments(process.argv.slice(2));
  if (parsed.help) {
    process.stdout.write(`${usage()}\n`);
    return;
  }
  const values = parsed.values;
  const outputNotes = values.get("--output-notes");
  const outputPlan = values.get("--output-plan");
  const sourceNotes = values.get("--source-notes");
  const backup = values.get("--v1-backup");
  if (backup && resolve(backup) === resolve(sourceNotes)) {
    throw new CatalogPublishError("v1_backup_path_not_independent");
  }
  if (outputNotes && outputPlan && resolve(outputNotes) === resolve(outputPlan)) {
    throw new CatalogPublishError("output_paths_conflict");
  }
  if (outputNotes) await requireIgnoredWorktreeOutput(outputNotes);

  const [currentCatalog, nextCatalog, sourceNotesInput, backupInput] =
    await Promise.all([
      readPrivateInput(values.get("--current-catalog")),
      readPrivateInput(values.get("--next-catalog")),
      readPrivateInput(sourceNotes),
      values.has("--v1-backup")
        ? readPrivateInput(values.get("--v1-backup"))
        : undefined,
    ]);
  if (
    backupInput &&
    backupInput.device === sourceNotesInput.device &&
    backupInput.inode === sourceNotesInput.inode
  ) {
    throw new CatalogPublishError("v1_backup_file_not_independent");
  }
  const planned = createCatalogPublishPlan({
    currentCatalogBytes: currentCatalog.bytes,
    nextCatalogBytes: nextCatalog.bytes,
    sourceNotesBytes: sourceNotesInput.bytes,
    v1BackupBytes: backupInput?.bytes,
    expectedV1BackupSha256: values.get("--expected-v1-backup-sha256"),
  });

  if (outputNotes) {
    await writeNewPrivateFile(outputNotes, planned.destinationNotesBytes);
  }
  if (outputPlan) {
    await writeNewPrivateFile(
      outputPlan,
      new TextEncoder().encode(stableJson(planned.report)),
    );
  }
  process.stdout.write(stableJson(planned.report));
}

try {
  await main();
} catch (error) {
  const code =
    error instanceof CatalogPublishError ? error.code : "catalog_publish_failed";
  process.stderr.write(`${JSON.stringify({error: code})}\n`);
  process.exitCode = code === "arguments_invalid" ? 2 : 1;
}
