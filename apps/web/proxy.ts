import { type NextRequest, NextResponse } from "next/server";

import { SESSION_COOKIE } from "./lib/session";

// Runs before every page and API request (Next 16 renamed middleware to proxy).
// 1. CSRF: a request that changes something must come from this site. SameSite=Lax already keeps the cookie off
//    cross-site POSTs in current browsers; checking Origin as well does not depend on the browser's cookie rules.
// 2. An optimistic login check: no cookie -> the login page (pages) or 401 (API). It only looks at whether the
//    cookie exists; the backend decides whether the session is valid.
// 3. 19b: a Content Security Policy with a fresh nonce per page. Next adds the nonce to its own scripts when it finds
//    it in the request's CSP header; anything else (an injected <script>, an image from another host) is blocked
//    by the browser even if the Markdown renderer lets it through.
const PUBLIC = ["/login", "/api/auth/login"];

// The site's own origin. request.nextUrl.origin is not it: `next start -H 127.0.0.1` reports localhost (seen in 19a,
// every same-site POST was refused). Behind a reverse proxy that rewrites Host, set APP_ORIGIN explicitly.
// `||`, not `??`: compose passes an unset ${APP_ORIGIN:-} as "" (19c: every login was refused in the container)
function ownOrigin(request: NextRequest): string {
  return process.env.APP_ORIGIN || `${request.nextUrl.protocol}//${request.headers.get("host")}`;
}

export function contentSecurityPolicy(nonce: string, https: boolean): string {
  // the 18b comparison (EventSource straight to the backend) needs the backend in connect-src; the BFF path does not
  const direct = process.env.NEXT_PUBLIC_BACKEND_URL ?? "";
  return [
    "default-src 'self'",
    `script-src 'self' 'nonce-${nonce}' 'strict-dynamic'${process.env.NODE_ENV === "development" ? " 'unsafe-eval'" : ""}`,
    `style-src 'self' 'nonce-${nonce}'`,
    // no data: / blob: and no other hosts: a model answer cannot make the browser fetch an attacker's URL
    "img-src 'self'",
    "font-src 'self'",
    `connect-src 'self'${direct ? ` ${direct}` : ""}`,
    "object-src 'none'",
    "frame-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
    // on plain http it would rewrite this site's own http:// URLs to https:// and break them
    ...(https ? ["upgrade-insecure-requests"] : []),
  ].join("; ");
}

function withPolicy(request: NextRequest): NextResponse {
  const nonce = Buffer.from(crypto.randomUUID()).toString("base64");
  const policy = contentSecurityPolicy(nonce, ownOrigin(request).startsWith("https:"));
  const headers = new Headers(request.headers);
  headers.set("x-nonce", nonce);
  headers.set("content-security-policy", policy);
  const response = NextResponse.next({ request: { headers } });
  response.headers.set("content-security-policy", policy);
  return response;
}

export function proxy(request: NextRequest) {
  const { pathname } = request.nextUrl;
  if (request.method !== "GET" && request.method !== "HEAD") {
    const origin = request.headers.get("origin");
    if (origin !== ownOrigin(request)) {
      return NextResponse.json({ title: "Cross-site request refused" }, { status: 403 });
    }
  }
  if (PUBLIC.includes(pathname) || request.cookies.has(SESSION_COOKIE)) {
    return pathname.startsWith("/api/") ? NextResponse.next() : withPolicy(request);
  }
  if (pathname.startsWith("/api/")) {
    return NextResponse.json({ title: "Not signed in" }, { status: 401 });
  }
  const login = new URL("/login", ownOrigin(request));
  login.searchParams.set("next", pathname + request.nextUrl.search);
  return NextResponse.redirect(login);
}

export const config = {
  // everything except Next's own static files
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
