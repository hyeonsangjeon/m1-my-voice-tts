#!/usr/bin/env node

import {readFile} from "node:fs/promises";

import {isPlayerCatalog} from "../shared/contracts.ts";

const catalogPath = process.argv[2];
if (!catalogPath) {
  console.error("Usage: npm run validate:catalog -- <catalog.json>");
  process.exitCode = 2;
} else {
  try {
    const payload = JSON.parse(await readFile(catalogPath, "utf8"));
    if (!isPlayerCatalog(payload)) {
      console.error("Catalog failed T07 schema-equivalent and semantic validation.");
      process.exitCode = 1;
    } else {
      console.log("T07 catalog validation passed.");
    }
  } catch {
    console.error("Catalog could not be read or parsed.");
    process.exitCode = 1;
  }
}
