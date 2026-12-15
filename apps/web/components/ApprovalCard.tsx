"use client";

import { useRef, useState } from "react";

import type { ActionRequest, Decision } from "@/lib/events";

/** A side-effect tool call waiting for a human: approve, edit the arguments then approve, or reject with a reason.
 *  One decision per task: the buttons lock after the first click, and a 409 (decided elsewhere, e.g. in another
 *  tab) is shown as such rather than as an error. */
export default function ApprovalCard({ taskId, requests }: { taskId: string; requests: ActionRequest[] }) {
  const request = requests[0];
  const [comment, setComment] = useState(String(request.args.comment ?? ""));
  const [reason, setReason] = useState("");
  const [state, setState] = useState<"idle" | "sending" | "sent" | "conflict" | "error">("idle");
  // a ref, not the state: two clicks in the same tick both see state === "idle" (it updates on the next render)
  const sent = useRef(false);

  async function decide(decision: Decision) {
    if (sent.current) return;
    sent.current = true;
    setState("sending");
    const r = await fetch(`/api/v1/tasks/${taskId}/decision`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ decisions: [decision] }),
    });
    setState(r.status === 202 ? "sent" : r.status === 409 ? "conflict" : "error");
  }

  const edited = comment !== String(request.args.comment ?? "");
  const locked = state !== "idle";
  return (
    <section className="approval" aria-labelledby="approval-title" role="region">
      <h2 id="approval-title">需要你批准</h2>
      <p>
        Agent 要调用 <code>{request.name}</code>, 这个操作会产生副作用(发出评论), 批准之前不会执行。
      </p>
      <dl>
        {Object.entries(request.args)
          .filter(([k]) => k !== "comment")
          .map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>
                <code>{String(v)}</code>
              </dd>
            </div>
          ))}
      </dl>
      {"comment" in request.args && (
        <>
          <label htmlFor="approval-comment">评论内容(可以修改)</label>
          <textarea
            id="approval-comment"
            rows={3}
            value={comment}
            disabled={locked}
            onChange={(e) => setComment(e.target.value)}
          />
        </>
      )}
      <div className="row">
        <button
          type="button"
          disabled={locked}
          onClick={() =>
            decide(edited ? { type: "edit", args: { ...request.args, comment } } : { type: "approve" })
          }
        >
          {edited ? "按修改后的内容批准" : "批准"}
        </button>
        <input
          aria-label="拒绝理由"
          placeholder="拒绝理由(可选)"
          value={reason}
          disabled={locked}
          onChange={(e) => setReason(e.target.value)}
        />
        <button
          type="button"
          className="secondary"
          disabled={locked}
          onClick={() => decide({ type: "reject", message: reason || "rejected by reviewer" })}
        >
          拒绝
        </button>
      </div>
      <p role="status" aria-live="polite" className="meta">
        {state === "sending" && "正在提交..."}
        {state === "sent" && "已提交, 任务继续执行"}
        {state === "conflict" && "这个请求已经处理过了(可能在别的页面里)"}
        {state === "error" && "提交失败, 请刷新后再试"}
      </p>
    </section>
  );
}
