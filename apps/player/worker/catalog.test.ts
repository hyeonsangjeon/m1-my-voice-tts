// @vitest-environment node

import publicFixture from "../../../fixtures/public/t07-player-catalog.public.json";
import {describe, expect, it, vi} from "vitest";

import {serveCatalog} from "./catalog";
import type {Env} from "./env";

function catalogObject(payload: unknown, size?: number): R2ObjectBody {
  const text = JSON.stringify(payload);
  return {
    key: "catalog/t07-player-catalog.v1.json",
    version: "version-1",
    size: size ?? text.length,
    etag: "catalog-etag",
    httpEtag: '"catalog-etag"',
    checksums: {},
    uploaded: new Date(0),
    httpMetadata: {contentType: "application/json"},
    customMetadata: {},
    range: undefined,
    storageClass: "Standard",
    ssecKeyMd5: undefined,
    body: new Response(text).body,
    bodyUsed: false,
    writeHttpMetadata() {},
    arrayBuffer: async () => new TextEncoder().encode(text).buffer,
    bytes: async () => new TextEncoder().encode(text),
    text: async () => text,
    json: async () => payload,
    blob: async () => new Blob([text]),
  } as unknown as R2ObjectBody;
}

function envWithCatalog(object: R2ObjectBody | null): Env {
  return {
    PRIVATE_AUDIO: {get: vi.fn(async () => object)},
  } as unknown as Env;
}

describe("private catalog endpoint", () => {
  it("serves a validated catalog with private cache semantics", async () => {
    const response = await serveCatalog(
      new Request("https://voice.example.com/api/catalog"),
      envWithCatalog(catalogObject(publicFixture)),
    );
    expect(response.status).toBe(200);
    expect(response.headers.get("Cache-Control")).toBe("private, no-store");
    expect(response.headers.get("ETag")).toBeNull();
    const payload = (await response.json()) as {schema_version: string};
    expect(payload.schema_version).toBe("t07-player-catalog.v1");
  });

  it("never reuses a private catalog from browser cache", async () => {
    const response = await serveCatalog(
      new Request("https://voice.example.com/api/catalog", {
        headers: {"If-None-Match": '"catalog-etag"'},
      }),
      envWithCatalog(catalogObject(publicFixture)),
    );
    expect(response.status).toBe(200);
    expect(response.headers.get("Cache-Control")).toBe("private, no-store");
  });

  it("fails closed for unknown fields, oversized catalogs, or missing objects", async () => {
    const unsafe = structuredClone(publicFixture) as typeof publicFixture & {
      storage_url?: string;
    };
    unsafe.storage_url = "https://example.invalid/private";

    const invalid = await serveCatalog(
      new Request("https://voice.example.com/api/catalog"),
      envWithCatalog(catalogObject(unsafe)),
    );
    expect(invalid.status).toBe(503);

    const oversized = await serveCatalog(
      new Request("https://voice.example.com/api/catalog"),
      envWithCatalog(catalogObject(publicFixture, 6 * 1024 * 1024)),
    );
    expect(oversized.status).toBe(503);

    const missing = await serveCatalog(
      new Request("https://voice.example.com/api/catalog"),
      envWithCatalog(null),
    );
    expect(missing.status).toBe(503);
  });
});
