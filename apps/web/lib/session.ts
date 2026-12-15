// 19a: the backend's per-user session token lives in an httpOnly cookie. Browser JS cannot read it (an XSS can still
// make requests as the user, but cannot carry the token away); SameSite=Lax keeps it off cross-site POSTs.
// No `server-only` here: proxy.ts imports the cookie name too.
export const SESSION_COOKIE = "ci_session";

// Secure (https only) by default. Chrome also accepts it on http://127.0.0.1 and localhost (secure origins);
// SESSION_COOKIE_SECURE=0 only for plain http under another host name, where the browser should drop it (not tested)
export function sessionCookie(token: string, expiresAt: number) {
  return {
    name: SESSION_COOKIE,
    value: token,
    httpOnly: true,
    secure: process.env.SESSION_COOKIE_SECURE !== "0",
    sameSite: "lax" as const,
    path: "/",
    expires: new Date(expiresAt * 1000),
  };
}
