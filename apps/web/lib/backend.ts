import "server-only";

// The API key lives only in the Next.js server process (BFF). `server-only` makes any client component that
// imports this module fail the build, so the key cannot end up in a browser bundle by accident.
const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:8017";

export function backendFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const key = process.env.CODEBASE_INTEL_API_KEY;
  if (key) headers.set("Authorization", `Bearer ${key}`);
  return fetch(`${BACKEND_URL}${path}`, { ...init, headers, cache: "no-store" });
}

export async function backendJson<T>(path: string): Promise<T> {
  const r = await backendFetch(path);
  if (!r.ok) throw new Error(`backend ${path}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

/** For parts of a page that can be left out: a failed call (429 from the per-key rate limit, a restart) gives the
 *  status instead of throwing, so the page still renders. All users of this BFF share one key, so one busy user
 *  can push everyone into the same 429 (week 18 notes §7). */
export async function backendTry<T>(path: string): Promise<{ data: T } | { status: number }> {
  try {
    const r = await backendFetch(path);
    return r.ok ? { data: (await r.json()) as T } : { status: r.status };
  } catch {
    return { status: 502 };
  }
}
