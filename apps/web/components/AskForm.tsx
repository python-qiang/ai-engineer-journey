"use client";

import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";

// only the unsent draft lives in the browser; tasks and answers come from the server
const DRAFT_KEY = "codebase-intel:draft";

import type { Problem, Repo, Task } from "@/lib/types";

export default function AskForm({ repos }: { repos: Repo[] }) {
  const router = useRouter();
  const ready = repos.filter((r) => r.status === "ready");
  const [repoId, setRepoId] = useState(ready[0]?.id ?? "");
  const [question, setQuestion] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const inFlight = useRef(false); // a second submit in the same tick would create a second task

  useEffect(() => {
    setQuestion(localStorage.getItem(DRAFT_KEY) ?? "");
  }, []);

  function change(text: string) {
    setQuestion(text);
    localStorage.setItem(DRAFT_KEY, text);
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!question.trim() || !repoId || inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setError(null);
    const r = await fetch(`/api/v1/repos/${repoId}/tasks`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (r.status === 202) {
      const task = (await r.json()) as Task;
      localStorage.removeItem(DRAFT_KEY);
      router.push(`/tasks/${task.id}`);
      return;
    }
    const body = (await r.json().catch(() => ({}))) as Partial<Problem>;
    setError(`${r.status} ${body.title ?? ""}${body.detail ? `: ${String(body.detail)}` : ""}`);
    inFlight.current = false;
    setBusy(false);
  }

  return (
    <form className="ask" onSubmit={submit} aria-label="提交问题">
      <label htmlFor="repo">仓库</label>
      <select id="repo" value={repoId} onChange={(e) => setRepoId(e.target.value)}>
        {ready.map((r) => (
          <option key={r.id} value={r.id}>
            {r.label}
          </option>
        ))}
      </select>
      <label htmlFor="question">问题</label>
      <textarea
        id="question"
        rows={4}
        maxLength={2000}
        value={question}
        placeholder="例如: 改了 Client.send 会影响哪些方法?"
        onChange={(e) => change(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) e.currentTarget.form?.requestSubmit();
        }}
      />
      <button type="submit" disabled={busy || !question.trim() || !repoId}>
        {busy ? "提交中..." : "提交 (Ctrl+Enter)"}
      </button>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
    </form>
  );
}
