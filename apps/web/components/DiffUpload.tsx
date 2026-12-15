"use client";

import { useRouter } from "next/navigation";
import { useRef, useState } from "react";

import type { Problem, Repo, Task } from "@/lib/types";

const MAX_BYTES = 60_000;
const SUFFIXES = [".diff", ".patch", ".txt"];

/** Checked here for a quick answer; the backend checks the same things again (the browser can be bypassed). */
export function checkDiffFile(name: string, size: number, text: string): string | null {
  if (!SUFFIXES.some((s) => name.toLowerCase().endsWith(s))) return `只接受 ${SUFFIXES.join(" / ")} 文件`;
  if (size > MAX_BYTES) return `文件超过 ${MAX_BYTES / 1000} KB`;
  if (!/^\+\+\+ /m.test(text) || !/^@@ /m.test(text)) return "这不像一个 diff(没有 +++ 文件头和 @@ 片段)";
  return null;
}

export default function DiffUpload({ repos }: { repos: Repo[] }) {
  const router = useRouter();
  const ready = repos.filter((r) => r.status === "ready");
  const [repoId, setRepoId] = useState(ready[0]?.id ?? "");
  const [depth, setDepth] = useState("2");
  const [message, setMessage] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const inFlight = useRef(false);
  const input = useRef<HTMLInputElement>(null);

  async function upload(file: File) {
    if (inFlight.current) return;
    const text = await file.text();
    const problem = checkDiffFile(file.name, file.size, text);
    if (problem) {
      setMessage(problem);
      return;
    }
    inFlight.current = true;
    setMessage("正在分析改动...");
    const form = new FormData();
    form.append("diff", file);
    form.append("depth", depth);
    const r = await fetch(`/api/v1/repos/${repoId}/diff`, { method: "POST", body: form });
    if (r.status === 202) {
      const body = (await r.json()) as { task: Task };
      router.push(`/tasks/${body.task.id}`);
      return;
    }
    const body = (await r.json().catch(() => ({}))) as Partial<Problem>;
    setMessage(`${r.status} ${body.title ?? ""}${body.detail ? `: ${String(body.detail)}` : ""}`);
    inFlight.current = false;
  }

  return (
    <div className="diff">
      <div className="row">
        <label htmlFor="diff-repo">仓库</label>
        <select id="diff-repo" value={repoId} onChange={(e) => setRepoId(e.target.value)}>
          {ready.map((r) => (
            <option key={r.id} value={r.id}>
              {r.label}
            </option>
          ))}
        </select>
        <label htmlFor="diff-depth">跳数</label>
        <select id="diff-depth" value={depth} onChange={(e) => setDepth(e.target.value)}>
          {["1", "2", "3"].map((d) => (
            <option key={d}>{d}</option>
          ))}
        </select>
      </div>
      <div
        className={`dropzone${over ? " over" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          const file = e.dataTransfer.files[0];
          if (file) void upload(file);
        }}
      >
        <p>把 diff / patch 文件拖到这里, 或者</p>
        <button type="button" className="secondary" onClick={() => input.current?.click()}>
          选择文件
        </button>
        <input
          ref={input}
          type="file"
          accept={SUFFIXES.join(",")}
          aria-label="选择 diff 文件"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void upload(file);
            e.target.value = "";
          }}
        />
      </div>
      <p role="status" aria-live="polite" className="meta">
        {message}
      </p>
    </div>
  );
}
