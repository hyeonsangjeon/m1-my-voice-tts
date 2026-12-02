// @vitest-environment node

import {describe, expect, it, vi} from "vitest";

import type {AccessTokenVerifier} from "./auth";
import type {Env} from "./env";
import {handleRequest} from "./index";

function makeEnv() {
  const assetsFetch = vi.fn(async () => new Response("<main>Voice Lab</main>", {
    headers: {"Content-Type": "text/html"},
  }));
  const env = {
    ASSETS: {fetch: assetsFetch},
    PRIVATE_AUDIO: {},
    TEAM_DOMAIN: "https://voice-team.cloudflareaccess.com",
    POLICY_AUD: "audience-id",
    ALLOWED_EMAIL: "owner@example.com",
  } as unknown as Env;
  return {env, assetsFetch};
}

const ownerVerifier: AccessTokenVerifier = vi.fn(async () => ({
  type: "app",
  email: "owner@example.com",
}));

function authorizedRequest(path = "/"): Request {
  return new Request(`https://voice.example.com${path}`, {
    headers: {"Cf-Access-Jwt-Assertion": "signed-token"},
  });
}

describe("Worker request boundary", () => {
  it("rejects unauthenticated requests before static assets", async () => {
    const {env, assetsFetch} = makeEnv();
    const response = await handleRequest(new Request("https://voice.example.com/"), env, {
      verifyAccessToken: ownerVerifier,
    });
    expect(response.status).toBe(401);
    expect(assetsFetch).not.toHaveBeenCalled();
  });

  it("serves static assets only after owner authentication and adds security headers", async () => {
    const {env, assetsFetch} = makeEnv();
    const response = await handleRequest(authorizedRequest(), env, {
      verifyAccessToken: ownerVerifier,
    });
    expect(response.status).toBe(200);
    expect(await response.text()).toContain("Voice Lab");
    expect(response.headers.get("Content-Security-Policy")).toContain("default-src 'self'");
    expect(response.headers.get("X-Frame-Options")).toBe("DENY");
    expect(assetsFetch).toHaveBeenCalledOnce();
  });

  it("does not fall through unknown API routes to static assets", async () => {
    const {env, assetsFetch} = makeEnv();
    const response = await handleRequest(authorizedRequest("/api/unknown"), env, {
      verifyAccessToken: ownerVerifier,
    });
    expect(response.status).toBe(404);
    expect(assetsFetch).not.toHaveBeenCalled();
  });

  it("routes the authenticated notes endpoint without exposing it through static assets", async () => {
    const {env, assetsFetch} = makeEnv();
    const response = await handleRequest(
      new Request("https://voice.example.com/api/notes", {
        method: "POST",
        headers: {"Cf-Access-Jwt-Assertion": "signed-token"},
      }),
      env,
      {verifyAccessToken: ownerVerifier},
    );
    expect(response.status).toBe(405);
    expect(response.headers.get("Allow")).toBe("GET, PUT");
    expect(response.headers.get("Cache-Control")).toBe("private, no-store");
    expect(assetsFetch).not.toHaveBeenCalled();
  });
});
