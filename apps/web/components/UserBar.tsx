import { cookies } from "next/headers";

import { backendFetch } from "@/lib/backend";
import { SESSION_COOKIE } from "@/lib/session";

// Who is signed in, and a logout button that works without JS (a plain form POST).
export default async function UserBar() {
  if (!(await cookies()).has(SESSION_COOKIE)) return null;
  let me: { username: string; role: string } | null = null;
  try {
    const r = await backendFetch("/v1/auth/me");
    if (r.ok) me = await r.json();
  } catch {
    // backend down: the page itself shows the error
  }
  if (!me) return null;
  return (
    <header className="userbar">
      <span>
        {me.username}
        {me.role === "admin" && " (admin)"}
      </span>
      <form method="post" action="/api/auth/logout">
        <button type="submit">退出登录</button>
      </form>
    </header>
  );
}
