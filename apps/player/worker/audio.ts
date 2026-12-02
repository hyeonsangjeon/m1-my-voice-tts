import type {Env} from "./env";
import {parseSingleByteRange, RangeNotSatisfiable} from "./range";

const OBJECT_ID_PATTERN = /^obj_[0-9a-f]{32}$/;

export function audioObjectKey(objectId: string): string | null {
  if (!OBJECT_ID_PATTERN.test(objectId)) return null;
  return `audio/${objectId.slice(4, 6)}/${objectId}.opus`;
}

function baseAudioHeaders(object: R2Object): Headers {
  const headers = new Headers();
  // Playback artifacts are contractually Ogg/Opus. Never trust object metadata
  // here: an HTML content type would turn a same-origin audio URL into a page.
  headers.set("Content-Type", "audio/ogg");
  headers.set("ETag", object.httpEtag);
  headers.set("Accept-Ranges", "bytes");
  headers.set("Cache-Control", "private, no-store");
  headers.set("Content-Disposition", "inline");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  headers.set("X-Content-Type-Options", "nosniff");
  return headers;
}

function rangeError(size: number): Response {
  return new Response("Range Not Satisfiable", {
    status: 416,
    headers: {
      "Accept-Ranges": "bytes",
      "Cache-Control": "private, no-store",
      "Content-Range": `bytes */${size}`,
      "Content-Type": "text/plain; charset=utf-8",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

export async function serveAudio(
  request: Request,
  env: Env,
  objectId: string,
): Promise<Response> {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("Method Not Allowed", {
      status: 405,
      headers: {Allow: "GET, HEAD"},
    });
  }

  const key = audioObjectKey(objectId);
  if (!key) return new Response("Not Found", {status: 404});

  const head = await env.PRIVATE_AUDIO.head(key);
  if (!head) return new Response("Not Found", {status: 404});

  const headers = baseAudioHeaders(head);
  if (request.method === "HEAD") {
    headers.set("Content-Length", String(head.size));
    return new Response(null, {status: 200, headers});
  }

  if (request.headers.has("If-Range")) {
    return new Response("If-Range is not supported", {
      status: 400,
      headers: {"Cache-Control": "private, no-store"},
    });
  }

  const rangeHeader = request.headers.get("Range");
  if (rangeHeader) {
    try {
      const range = parseSingleByteRange(rangeHeader, head.size);
      const object = await env.PRIVATE_AUDIO.get(key, {
        range: {offset: range.offset, length: range.length},
      });
      if (!object) return new Response("Not Found", {status: 404});

      const partialHeaders = baseAudioHeaders(object);
      partialHeaders.set(
        "Content-Range",
        `bytes ${range.start}-${range.end}/${head.size}`,
      );
      partialHeaders.set("Content-Length", String(range.length));
      return new Response(object.body, {
        status: 206,
        headers: partialHeaders,
      });
    } catch (error) {
      if (error instanceof RangeNotSatisfiable) return rangeError(head.size);
      throw error;
    }
  }

  const object = await env.PRIVATE_AUDIO.get(key);
  if (!object) return new Response("Not Found", {status: 404});
  const fullHeaders = baseAudioHeaders(object);
  fullHeaders.set("Content-Length", String(object.size));
  return new Response(object.body, {status: 200, headers: fullHeaders});
}
