import {
  createRemoteJWKSet,
  jwtVerify,
  type JWTPayload,
} from "jose";

import type {Env} from "./env";

export interface AuthenticatedPrincipal {
  email: string;
}

export type AccessTokenVerifier = (
  token: string,
  env: Env,
) => Promise<JWTPayload>;

const jwksByTeamDomain = new Map<
  string,
  ReturnType<typeof createRemoteJWKSet>
>();

export function canonicalTeamDomain(value: string): string | null {
  try {
    const url = new URL(value.trim());
    if (
      url.protocol !== "https:" ||
      url.username ||
      url.password ||
      url.pathname !== "/" ||
      url.search ||
      url.hash
    ) {
      return null;
    }
    return url.origin;
  } catch {
    return null;
  }
}

export const verifyAccessToken: AccessTokenVerifier = async (token, env) => {
  const teamDomain =
    typeof env.TEAM_DOMAIN === "string"
      ? canonicalTeamDomain(env.TEAM_DOMAIN)
      : null;
  const policyAudience =
    typeof env.POLICY_AUD === "string" ? env.POLICY_AUD.trim() : "";
  if (!teamDomain || !policyAudience) {
    throw new Error("Cloudflare Access is not configured");
  }

  let jwks = jwksByTeamDomain.get(teamDomain);
  if (!jwks) {
    jwks = createRemoteJWKSet(
      new URL("/cdn-cgi/access/certs", `${teamDomain}/`),
    );
    jwksByTeamDomain.set(teamDomain, jwks);
  }

  const {payload} = await jwtVerify(token, jwks, {
    issuer: teamDomain,
    audience: policyAudience,
    algorithms: ["RS256"],
  });
  return payload;
};

export async function authenticate(
  request: Request,
  env: Env,
  verifier: AccessTokenVerifier = verifyAccessToken,
): Promise<AuthenticatedPrincipal | null> {
  const token = request.headers.get("Cf-Access-Jwt-Assertion");
  const allowedEmail =
    typeof env.ALLOWED_EMAIL === "string"
      ? env.ALLOWED_EMAIL.trim().toLowerCase()
      : "";
  if (!token || !allowedEmail || !allowedEmail.includes("@")) return null;

  try {
    const payload = await verifier(token, env);
    if (payload.type !== "app" || typeof payload.email !== "string") {
      return null;
    }
    const email = payload.email.trim().toLowerCase();
    return email === allowedEmail ? {email} : null;
  } catch {
    return null;
  }
}
