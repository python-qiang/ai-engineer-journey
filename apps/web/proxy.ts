import { type NextRequest, NextResponse } from "next/server";

import { SESSION_COOKIE } from "./lib/session";

// Runs before every page and API request (Next 16 renamed middleware to proxy).
// 1. CSRF: a request that changes something must come from this site. SameSite=Lax already keeps the cookie off
//    cross-site POSTs in current browsers; checking Origin as well does not depend on the browser's cookie rules.
// 2. An optimistic login check: no cookie -> the login page (pages) or 401 (API). It only looks at whether the
//    cookie exists; the backend decides whether the session is valid.
const PUBLIC = ["/login", "/api/auth/login"];

// The site's own origin. request.nextUrl.origin is not it: `next start -H 127.0.0.1` reports localhost (seen in 19a,
// every same-site POST was refused). Behind a reverse proxy that rewrites Host, set APP_ORIGIN explicitly.
function ownOrigin(request: NextRequest): string {
  return process.env.APP_ORIGIN ?? `${request.nextUrl.protocol}//${request.headers.get("host")}`;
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
    return NextResponse.next();
  }
  if (pathname.startsWith("/api/")) {
    return NextResponse.json({ title: "Not signed in" }, { status: 401 });
  }
  const login = new URL("/login", request.url);
  login.searchParams.set("next", pathname + request.nextUrl.search);
  return NextResponse.redirect(login);
}

export const config = {
  // everything except Next's own static files
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
