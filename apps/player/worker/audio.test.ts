// @vitest-environment node

import {describe, expect, it, vi} from "vitest";

import {audioObjectKey, serveAudio} from "./audio";
import type {Env} from "./env";

const OBJECT_ID = "obj_0123456789abcdef0123456789abcdef";

function objectMetadata(size: number, contentType = "audio/ogg"): R2Object {
  return {
    key: `audio/01/${OBJECT_ID}.opus`,
    version: "version-1",
    size,
    etag: "etag-value",
    httpEtag: '"etag-value"',
    checksums: {},
    uploaded: new Date(0),
    httpMetadata: {contentType},
    customMetadata: {},
    range: undefined,
    storageClass: "Standard",
    ssecKeyMd5: undefined,
    writeHttpMetadata(headers: Headers) {
      headers.set("Content-Type", contentType);
    },
  } as R2Object;
}

function objectBody(text: string): R2ObjectBody {
  const metadata = objectMetadata(text.length);
  const body = new Response(text).body;
  return {
    ...metadata,
    body,
    bodyUsed: false,
    arrayBuffer: async () => new TextEncoder().encode(text).buffer,
    bytes: async () => new TextEncoder().encode(text),
    text: async () => text,
    json: async () => JSON.parse(text),
    blob: async () => new Blob([text]),
  } as R2ObjectBody;
}

function makeEnv() {
  const head = vi.fn(async () => objectMetadata(10));
  const get = vi.fn(async (_key: string, options?: R2GetOptions) =>
    options?.range ? objectBody("2345") : objectBody("0123456789"),
  );
  return {
    env: {PRIVATE_AUDIO: {head, get}} as unknown as Env,
    head,
    get,
  };
}

describe("private R2 audio streaming", () => {
  it("maps only opaque object IDs to a fixed private key prefix", () => {
    expect(audioObjectKey(OBJECT_ID)).toBe(`audio/01/${OBJECT_ID}.opus`);
    expect(audioObjectKey("../../catalog/secret")).toBeNull();
    expect(audioObjectKey("obj_0123456789abcdef0123456789abcdef%2fsecret")).toBeNull();
  });

  it("serves a single valid range with media headers", async () => {
    const {env, get} = makeEnv();
    const response = await serveAudio(
      new Request(`https://voice.example.com/api/audio/${OBJECT_ID}`, {
        headers: {Range: "bytes=2-5"},
      }),
      env,
      OBJECT_ID,
    );
    expect(response.status).toBe(206);
    expect(response.headers.get("Content-Range")).toBe("bytes 2-5/10");
    expect(response.headers.get("Content-Length")).toBe("4");
    expect(response.headers.get("Cache-Control")).toBe("private, no-store");
    expect(await response.text()).toBe("2345");
    expect(get).toHaveBeenCalledWith(expect.any(String), {
      range: {offset: 2, length: 4},
    });
  });

  it("forces the safe playback content type instead of trusting R2 metadata", async () => {
    const object = objectMetadata(10, "text/html");
    const env = {
      PRIVATE_AUDIO: {
        head: vi.fn(async () => object),
        get: vi.fn(async () => ({...objectBody("0123456789"), httpMetadata: {contentType: "text/html"}})),
      },
    } as unknown as Env;
    const response = await serveAudio(
      new Request(`https://voice.example.com/api/audio/${OBJECT_ID}`),
      env,
      OBJECT_ID,
    );
    expect(response.headers.get("Content-Type")).toBe("audio/ogg");
    expect(response.headers.get("X-Content-Type-Options")).toBe("nosniff");
  });

  it("rejects multi-range and If-Range requests", async () => {
    const {env, get} = makeEnv();
    const multiRange = await serveAudio(
      new Request(`https://voice.example.com/api/audio/${OBJECT_ID}`, {
        headers: {Range: "bytes=0-1,4-5"},
      }),
      env,
      OBJECT_ID,
    );
    expect(multiRange.status).toBe(416);
    expect(multiRange.headers.get("Content-Range")).toBe("bytes */10");
    expect(get).not.toHaveBeenCalled();

    const ifRange = await serveAudio(
      new Request(`https://voice.example.com/api/audio/${OBJECT_ID}`, {
        headers: {"If-Range": '"etag"'},
      }),
      env,
      OBJECT_ID,
    );
    expect(ifRange.status).toBe(400);
  });
});
