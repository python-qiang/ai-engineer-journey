"use client";

import { useRouter } from "next/navigation";
import { useRef, useState } from "react";

import type { Problem, Task } from "@/lib/types";

/** Stop / regenerate / edit and resend. Stop asks the backend to cancel (closing the page only stops *watching*);
 *  regenerate and edit submit a new task whose parent_id is this one, so the old answer stays as a version. */
export default function TaskControls({
  task,
  ended,
  status,
}: {
  task: Task;
  ended: boolean;
  status: string;
}) {
  const router = useRouter();
  const [busy, setBusy] = useState<"stop" | "submit" | null>(null);
  const [editing, setEditing] = useState(false);
  const [question, setQuestion] = useState(task.question);
  const [error, setError] = useState<string | null>(null);
  const inFlight = useRef(false); // state updates on the next render; two clicks in one tick would both pass

  async function stop() {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy("stop");
    setError(null);
    const r = await fetch(`/api/v1/tasks/${task.id}/cancel`, { method: "POST" });
    if (!r.ok) {
      // 19a: a refused cancel (429, a restart) left the button stuck on "正在停止..." with no way to try again
      setError(`停止失败: HTTP ${r.status}, 可以再试一次`);
      inFlight.current = false;
      setBusy(null);
    }
    // the button stays busy until the event stream reports cancelled (the step in flight finishes first)
  }

  async function resubmit(text: string) {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy("submit");
    setError(null);
    const r = await fetch(`/api/v1/repos/${task.repo_id}/tasks`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question: text, parent_id: task.id }),
    });
    if (r.status === 202) {
      router.push(`/tasks/${((await r.json()) as Task).id}`);
      return;
    }
    const body = (await r.json().catch(() => ({}))) as Partial<Problem>;
    setError(`${r.status} ${body.title ?? ""}`);
    inFlight.current = false;
    setBusy(null);
  }

  if (!ended) {
    const stopping = busy === "stop" || status === "cancelling";
    return (
      <div className="controls">
        <button type="button" className="secondary" onClick={stop} disabled={stopping}>
          {stopping ? "正在停止..." : "停止"}
        </button>
        {error && (
          <span role="alert" className="error">
            {error}
          </span>
        )}
      </div>
    );
  }
  return (
    <div className="controls">
      {editing ? (
        <form
          className="ask"
          onSubmit={(e) => {
            e.preventDefault();
            if (question.trim()) void resubmit(question);
          }}
        >
          <label htmlFor="edit-question">修改问题后重新提交</label>
          <textarea
            id="edit-question"
            rows={3}
            maxLength={2000}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />
          <div className="row">
            <button type="submit" disabled={busy !== null || !question.trim()}>
              提交新版本
            </button>
            <button type="button" className="secondary" onClick={() => setEditing(false)}>
              取消
            </button>
          </div>
        </form>
      ) : (
        <div className="row">
          <button type="button" onClick={() => resubmit(task.question)} disabled={busy !== null}>
            重新生成
          </button>
          <button type="button" className="secondary" onClick={() => setEditing(true)} disabled={busy !== null}>
            编辑问题
          </button>
        </div>
      )}
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
    </div>
  );
}
