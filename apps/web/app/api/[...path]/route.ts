import { cookies } from "next/headers";

import { backendFetch } from "@/lib/backend";
import { SESSION_COOKIE } from "@/lib/session";

// BFF proxy: the browser calls /api/v1/..., this handler adds the user's session token (from the httpOnly cookie)
// and forwards to the backend. Only the routes the UI needs are forwarded: an open proxy would let a page script
// reach any backend path with the user's credentials (/mcp, admin exports).
const ID = "[A-Za-z0-9_-]{1,64}";
const ROUTES: [string, RegExp][] = [
  ["GET", new RegExp(`^v1/repos$`)],
  ["GET", new RegExp(`^v1/repos/${ID}$`)],
  ["GET", new RegExp(`^v1/repos/${ID}/map$`)],
  ["GET", new RegExp(`^v1/repos/${ID}/source$`)],
  ["POST", new RegExp(`^v1/repos/${ID}/tasks$`)],
  ["POST", new RegExp(`^v1/repos/${ID}/diff$`)],
  ["GET", new RegExp(`^v1/tasks$`)],
  ["GET", new RegExp(`^v1/tasks/${ID}$`)],
  ["GET", new RegExp(`^v1/tasks/${ID}/events$`)],
  ["POST", new RegExp(`^v1/tasks/${ID}/cancel$`)],
  ["POST", new RegExp(`^v1/tasks/${ID}/decision$`)],
  ["GET", new RegExp(`^v1/tasks/${ID}/feedback$`)],
  ["POST", new RegExp(`^v1/tasks/${ID}/feedback$`)],
  // a 60-second token for one task, only for the "direct EventSource to the backend" comparison (18b)
  ["POST", new RegExp(`^v1/tasks/${ID}/stream-token$`)],
];
const FORWARD_REQUEST = ["content-type", "last-event-id", "x-request-id"];
const FORWARD_RESPONSE = ["content-type", "retry-after", "x-request-id", "cache-control", "location"];
const MAX_BODY = 64 * 1024;

type Context = { params: Promise<{ path: string[] }> };

function problem(status: number, title: string): Response {
  return Response.json(
    { type: "about:blank", title, status },
    { status, headers: { "content-type": "application/problem+json" } },
  );
}

async function proxy(request: Request, { params }: Context): Promise<Response> {
  const path = (await params).path.join("/");
  if (!ROUTES.some(([method, re]) => method === request.method && re.test(path))) {
    return problem(404, "Not Found");
  }
  const headers = new Headers();
  for (const name of FORWARD_REQUEST) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  let body: ArrayBuffer | undefined;
  if (request.method === "POST") {
    // bytes, not text: a multipart upload must reach the backend exactly as sent (boundary, file bytes)
    body = await request.arrayBuffer();
    if (body.byteLength > MAX_BODY) return problem(413, "Payload Too Large");
  }
  const search = new URL(request.url).search;
  let upstream: Response;
  try {
    // request.signal: when the browser goes away, the upstream connection is closed too (it does NOT cancel the task)
    upstream = await backendFetch(`/${path}${search}`, {
      method: request.method,
      headers,
      body,
      signal: request.signal,
    });
  } catch {
    return problem(502, "Backend unreachable");
  }
  if (upstream.status === 401) {
    // the session expired or was ended elsewhere: drop the cookie, so the next page load goes to the login page
    (await cookies()).delete(SESSION_COOKIE);
  }
  const out = new Headers();
  for (const name of FORWARD_RESPONSE) {
    const value = upstream.headers.get(name);
    if (value) out.set(name, value);
  }
  if (out.get("content-type")?.startsWith("text/event-stream")) {
    out.set("cache-control", "no-cache, no-transform");
    out.set("x-accel-buffering", "no");
  }
  return new Response(upstream.body, { status: upstream.status, headers: out });
}

export const GET = proxy;
export const POST = proxy;
export const dynamic = "force-dynamic";
