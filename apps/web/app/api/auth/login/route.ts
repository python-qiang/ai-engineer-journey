import { cookies } from "next/headers";

import { sessionCookie } from "@/lib/session";

const BACKEND_URL = process.env.BACKEND_URL || "http://127.0.0.1:8017";

// Login goes to the backend, which checks the password and issues a session for this user only. The token is put
// into the httpOnly cookie and never returned to the page.
export async function POST(request: Request): Promise<Response> {
  let body: { username?: unknown; password?: unknown };
  try {
    body = await request.json();
  } catch {
    return Response.json({ title: "Bad Request" }, { status: 400 });
  }
  let upstream: Response;
  try {
    upstream = await fetch(`${BACKEND_URL}/v1/auth/login`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ username: body.username, password: body.password }),
      cache: "no-store",
    });
  } catch {
    return Response.json({ title: "Backend unreachable" }, { status: 502 });
  }
  if (!upstream.ok) {
    const problem = await upstream.json().catch(() => ({}));
    const headers = new Headers();
    const retry = upstream.headers.get("retry-after");
    if (retry) headers.set("retry-after", retry);
    return Response.json(
      { title: problem.title ?? "Login failed", detail: problem.detail },
      { status: upstream.status, headers },
    );
  }
  const session = (await upstream.json()) as { token: string; expires_at: number; user: unknown };
  (await cookies()).set(sessionCookie(session.token, session.expires_at));
  return Response.json({ user: session.user });
}

export const dynamic = "force-dynamic";
