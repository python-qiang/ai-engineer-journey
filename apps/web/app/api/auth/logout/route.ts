import { cookies } from "next/headers";

import { backendFetch } from "@/lib/backend";
import { SESSION_COOKIE } from "@/lib/session";

// Ends the session on the backend too: deleting only the cookie would leave a copied token valid until it expires.
// A plain form POST (no JS needed), answered with a redirect to the login page.
export async function POST(): Promise<Response> {
  try {
    await backendFetch("/v1/auth/logout", { method: "POST" });
  } catch {
    // backend down: the cookie is still removed; the session runs out on its own
  }
  (await cookies()).delete(SESSION_COOKIE);
  // a relative Location: request.url says localhost under `next start -H 127.0.0.1` (19a), and the CSP's
  // form-action 'self' blocks a form whose redirect leaves the site (found in 19b: logout stopped working)
  return new Response(null, { status: 303, headers: { location: "/login" } });
}

export const dynamic = "force-dynamic";
