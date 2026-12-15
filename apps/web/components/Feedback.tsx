"use client";

import { useEffect, useRef, useState } from "react";

type Rating = "up" | "down";

/** 👍 / 👎 on a finished task. 👎 asks what was wrong (optional): that sentence is what makes the exported case
 *  useful for whoever writes its expected answer. */
export default function Feedback({ taskId }: { taskId: string }) {
  const [rating, setRating] = useState<Rating | null>(null);
  const [comment, setComment] = useState("");
  const [saved, setSaved] = useState<string | null>(null);
  const inFlight = useRef(false);

  useEffect(() => {
    void fetch(`/api/v1/tasks/${taskId}/feedback`)
      .then((r) => (r.ok ? r.json() : null))
      .then((f: { rating: Rating; comment: string | null } | null) => {
        if (f) {
          setRating(f.rating);
          setComment(f.comment ?? "");
        }
      });
  }, [taskId]);

  async function send(next: Rating, text = comment) {
    if (inFlight.current) return;
    inFlight.current = true;
    setRating(next);
    const r = await fetch(`/api/v1/tasks/${taskId}/feedback`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ rating: next, comment: next === "down" && text ? text : null }),
    });
    setSaved(r.ok ? "已记录, 谢谢" : `记录失败: HTTP ${r.status}`);
    inFlight.current = false;
  }

  return (
    <section className="feedback" aria-label="这个回答有用吗">
      <span>这个回答有用吗?</span>
      <button type="button" className="secondary" aria-pressed={rating === "up"} onClick={() => send("up")}>
        <span aria-hidden="true">👍</span> 有用
      </button>
      <button type="button" className="secondary" aria-pressed={rating === "down"} onClick={() => send("down")}>
        <span aria-hidden="true">👎</span> 没用
      </button>
      {rating === "down" && (
        <form
          className="row"
          onSubmit={(e) => {
            e.preventDefault();
            void send("down");
          }}
        >
          <input
            aria-label="哪里不对"
            placeholder="哪里不对? 例如: 漏了 AsyncClient"
            maxLength={500}
            value={comment}
            onChange={(e) => setComment(e.target.value)}
          />
          <button type="submit">提交</button>
        </form>
      )}
      <span role="status" aria-live="polite" className="meta">
        {saved}
      </span>
    </section>
  );
}
