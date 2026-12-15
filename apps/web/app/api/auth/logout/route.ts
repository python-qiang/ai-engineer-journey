import { cookies } from "next/headers";

import { backendFetch } from "@/lib/backend";
import { SESSION_COOKIE } from "@/lib/session";

// Ends the session on the backend too: deleting only the cookie would leave a copied token valid until it expires.
// A plain form POST (no JS needed), answered with a redirect to the login page.
export async function POST(request: Request): Promise<Response> {
  try {
    await backendFetch("/v1/auth/logout", { method: "POST" });
  } catch {
    // backend down: the cookie is still removed; the session runs out on its own
  }
  (await cookies()).delete(SESSION_COOKIE);
  return Response.redirect(new URL("/login", request.url), 303);
}

export const dynamic = "force-dynamic";
