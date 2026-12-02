import {isPlayerCatalog, type PlayerCatalog} from "../shared/contracts";
import type {Env} from "./env";

const CATALOG_KEY = "catalog/t07-player-catalog.v1.json";
const MAX_CATALOG_BYTES = 5 * 1024 * 1024;

export async function readCurrentCatalog(env: Env): Promise<PlayerCatalog | null> {
  const object = await env.PRIVATE_AUDIO.get(CATALOG_KEY);
  if (!object || object.size > MAX_CATALOG_BYTES) return null;

  try {
    const payload: unknown = JSON.parse(await object.text());
    return isPlayerCatalog(payload) ? payload : null;
  } catch {
    return null;
  }
}

export async function serveCatalog(request: Request, env: Env): Promise<Response> {
  if (request.method !== "GET") {
    return new Response("Method Not Allowed", {
      status: 405,
      headers: {Allow: "GET"},
    });
  }

  const catalog = await readCurrentCatalog(env);
  if (!catalog) {
    return new Response("Catalog unavailable", {
      status: 503,
      headers: {"Cache-Control": "private, no-store"},
    });
  }

  return Response.json(catalog, {
    headers: {
      "Cache-Control": "private, no-store",
      "Content-Type": "application/json; charset=utf-8",
      "X-Content-Type-Options": "nosniff",
    },
  });
}
