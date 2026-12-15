"use client";

import { useRef, useState } from "react";

// `next` comes from the URL, so anyone can put a link into it; only same-site paths are followed
// ("//evil.example" is a protocol-relative URL to another site).
export function safeNext(next: string | null): string {
  return next && next.startsWith("/") && !next.startsWith("//") && !next.startsWith("/\\") ? next : "/";
}

export default function LoginForm({ next }: { next: string | null }) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const sending = useRef(false);

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (sending.current) return;
    sending.current = true;
    setBusy(true);
    setError(null);
    const form = new FormData(e.currentTarget);
    try {
      const r = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ username: form.get("username"), password: form.get("password") }),
      });
      if (r.ok) {
        // a full navigation, so server components render with the new cookie
        window.location.assign(safeNext(next));
        return;
      }
      setError(
        r.status === 429
          ? `尝试次数太多, ${r.headers.get("retry-after") ?? "几"} 秒后再试`
          : r.status === 401
            ? "用户名或密码不对"
            : `登录失败(HTTP ${r.status})`,
      );
    } catch {
      setError("连不上服务, 稍后再试");
    }
    sending.current = false;
    setBusy(false);
  }

  return (
    <form onSubmit={submit} className="login" aria-describedby={error ? "login-error" : undefined}>
      <label htmlFor="username">用户名</label>
      <input id="username" name="username" autoComplete="username" required />
      <label htmlFor="password">密码</label>
      <input id="password" name="password" type="password" autoComplete="current-password" required />
      <button type="submit" disabled={busy}>
        {busy ? "登录中…" : "登录"}
      </button>
      {error && (
        <p id="login-error" role="alert" className="error">
          {error}
        </p>
      )}
    </form>
  );
}
