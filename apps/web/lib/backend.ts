import "server-only";

import { cookies } from "next/headers";
import { redirect } from "next/navigation";

import { SESSION_COOKIE } from "./session";

// 19a: the BFF holds no key of its own. Each request carries the signed-in user's session token from the httpOnly
// cookie, so the backend authenticates, rate-limits and bills every user separately (week 18 shared one key).
// `server-only` makes any client component that imports this module fail the build.
const BACKEND_URL = process.env.BACKEND_URL || "http://127.0.0.1:8017";

export async function backendFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  if (token) headers.set("Authorization", `Bearer ${token}`);
  return fetch(`${BACKEND_URL}${path}`, { ...init, headers, cache: "no-store" });
}

/** For server components: an expired or ended session sends the user to the login page. */
export async function backendJson<T>(path: string): Promise<T> {
  const r = await backendFetch(path);
  if (r.status === 401) redirect("/login");
  if (!r.ok) throw new Error(`backend ${path}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

/** For parts of a page that can be left out: a failed call (429, a restart) gives the status instead of throwing,
 *  so the page still renders. 401 still goes to the login page. */
export async function backendTry<T>(path: string): Promise<{ data: T } | { status: number }> {
  let r: Response;
  try {
    r = await backendFetch(path);
  } catch {
    return { status: 502 };
  }
  if (r.status === 401) redirect("/login");
  return r.ok ? { data: (await r.json()) as T } : { status: r.status };
}
