import {authenticate, type AccessTokenVerifier} from "./auth";
import {serveAudio} from "./audio";
import {serveCatalog} from "./catalog";
import type {Env} from "./env";
import {serveNotes} from "./notes";

const AUDIO_ROUTE = /^\/api\/audio\/(obj_[0-9a-f]{32})$/;

export interface WorkerDependencies {
  verifyAccessToken?: AccessTokenVerifier;
}

function unauthorized(): Response {
  return new Response("Unauthorized", {
    status: 401,
    headers: {
      "Cache-Control": "no-store",
      "Content-Type": "text/plain; charset=utf-8",
      "WWW-Authenticate": "Cloudflare-Access",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

function secureStaticResponse(response: Response): Response {
  const headers = new Headers(response.headers);
  headers.set("Cache-Control", "private, no-store");
  headers.set(
    "Content-Security-Policy",
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
  );
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  headers.set("Referrer-Policy", "no-referrer");
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("X-Frame-Options", "DENY");
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

export async function handleRequest(
  request: Request,
  env: Env,
  dependencies: WorkerDependencies = {},
): Promise<Response> {
  const principal = await authenticate(
    request,
    env,
    dependencies.verifyAccessToken,
  );
  if (!principal) return unauthorized();

  const url = new URL(request.url);
  if (url.pathname === "/api/catalog") {
    return serveCatalog(request, env);
  }

  if (url.pathname === "/api/notes") {
    return serveNotes(request, env);
  }

  const audioMatch = AUDIO_ROUTE.exec(url.pathname);
  if (audioMatch) {
    return serveAudio(request, env, audioMatch[1]);
  }

  if (url.pathname.startsWith("/api/")) {
    return Response.json(
      {error: "Not found"},
      {
        status: 404,
        headers: {
          "Cache-Control": "no-store",
          "X-Content-Type-Options": "nosniff",
        },
      },
    );
  }

  return secureStaticResponse(await env.ASSETS.fetch(request));
}

export default {
  fetch(request, env) {
    return handleRequest(request, env);
  },
} satisfies ExportedHandler<Env>;
