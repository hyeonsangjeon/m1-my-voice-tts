// @vitest-environment node

import type {JWTPayload} from "jose";
import {describe, expect, it, vi} from "vitest";

import {
  authenticate,
  canonicalTeamDomain,
  type AccessTokenVerifier,
} from "./auth";
import type {Env} from "./env";

const env = {
  TEAM_DOMAIN: "https://voice-team.cloudflareaccess.com",
  POLICY_AUD: "audience-id",
  ALLOWED_EMAIL: "owner@example.com",
} as Env;

function requestWithToken(): Request {
  return new Request("https://voice.example.com/", {
    headers: {"Cf-Access-Jwt-Assertion": "signed-token"},
  });
}

describe("Cloudflare Access authentication", () => {
  it("canonicalizes a whitespace-padded team origin and rejects broader URLs", () => {
    expect(
      canonicalTeamDomain("  https://Voice-Team.cloudflareaccess.com  "),
    ).toBe("https://voice-team.cloudflareaccess.com");

    for (const value of [
      "http://voice-team.cloudflareaccess.com",
      "https://voice-team.cloudflareaccess.com/path",
      "https://owner:secret@voice-team.cloudflareaccess.com",
      "https://voice-team.cloudflareaccess.com/?query=1",
      "not-a-url",
    ]) {
      expect(canonicalTeamDomain(value)).toBeNull();
    }
  });

  it("accepts only an app token for the exact configured email", async () => {
    const verifier: AccessTokenVerifier = vi.fn(async () => ({
      type: "app",
      email: "OWNER@example.com",
    }));

    await expect(authenticate(requestWithToken(), env, verifier)).resolves.toEqual({
      email: "owner@example.com",
    });
  });

  it.each([
    {type: "app", email: "someone-else@example.com"},
    {type: "service_token", email: "owner@example.com"},
    {type: "app"},
  ] satisfies JWTPayload[])("rejects non-owner payload %#", async (payload) => {
    const verifier: AccessTokenVerifier = vi.fn(async () => payload);
    await expect(authenticate(requestWithToken(), env, verifier)).resolves.toBeNull();
  });

  it("fails closed without a token or when verification throws", async () => {
    const verifier: AccessTokenVerifier = vi.fn(async () => {
      throw new Error("bad signature");
    });
    await expect(authenticate(new Request("https://voice.example.com/"), env, verifier)).resolves.toBeNull();
    await expect(authenticate(requestWithToken(), env, verifier)).resolves.toBeNull();
  });

  it("fails closed before production secrets are configured", async () => {
    const verifier: AccessTokenVerifier = vi.fn(async () => ({
      type: "app",
      email: "owner@example.com",
    }));

    await expect(
      authenticate(requestWithToken(), {} as Env, verifier),
    ).resolves.toBeNull();
    expect(verifier).not.toHaveBeenCalled();
  });
});
