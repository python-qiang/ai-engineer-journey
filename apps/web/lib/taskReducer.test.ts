import { describe, expect, it } from "vitest";

import type { TaskEvent } from "./events";
import { initialState, taskReducer, visibleAnswer } from "./taskReducer";

let id = 0;
const e = (event: Record<string, unknown>) => ({ id: ++id, ts: 0, ...event }) as TaskEvent;

function run(events: TaskEvent[]) {
  return taskReducer(initialState, { kind: "events", events });
}

describe("taskReducer", () => {
  const events = (() => {
    id = 0;
    return [
      e({ type: "status", to: "running" }),
      e({ type: "model_start", node: "model" }),
      e({ type: "token", node: "model", text: "先查一下" }),
      e({ type: "model_end", node: "model", tool_calls: ["find_symbol"], input_tokens: 10, output_tokens: 2 }),
      e({ type: "tool_start", name: "find_symbol", args: { name: "Client.send" } }),
      e({ type: "step", node: "tools", messages: 1, tool_results: [{ name: "find_symbol", status: "success", preview: "{}" }] }),
      e({ type: "model_start", node: "model" }),
      e({ type: "token", node: "model", text: "答" }),
      e({ type: "token", node: "model", text: "案" }),
    ];
  })();

  it("builds the timeline and streams only the answering call's text", () => {
    const s = run(events);
    expect(s.timeline.map((i) => i.kind)).toEqual(["model", "tool", "model"]);
    expect(s.timeline[1]).toMatchObject({ status: "success", name: "find_symbol" });
    expect(visibleAnswer(s)).toBe("答案");
    expect(s.tokens).toBe(12);
  });

  it("ignores events it has already applied (a replay after reconnecting)", () => {
    const once = run(events);
    const twice = taskReducer(once, { kind: "events", events: events.slice(4) });
    expect(twice).toBe(once);
  });

  it("is the same state whether events come one by one or in one batch", () => {
    const batched = run(events);
    const single = events.reduce((s, ev) => taskReducer(s, { kind: "events", events: [ev] }), initialState);
    expect(single).toEqual(batched);
  });

  it("does not mutate the previous state", () => {
    const before = run(events.slice(0, 3));
    const snapshot = JSON.stringify(before);
    taskReducer(before, { kind: "events", events: events.slice(3) });
    expect(JSON.stringify(before)).toBe(snapshot);
  });

  it("shows the approval request, clears it on decision, and closes on end", () => {
    let s = run([
      e({ type: "interrupt", requests: [{ action_requests: [{ id: "c2", name: "post_review_comment", args: {} }] }] }),
    ]);
    expect(s.approval?.[0].name).toBe("post_review_comment");
    s = taskReducer(s, { kind: "events", events: [e({ type: "decision", decision: [{ type: "approve" }] })] });
    expect(s.approval).toBeNull();
    s = taskReducer(s, { kind: "events", events: [e({ type: "end", status: "succeeded" })] });
    expect(s).toMatchObject({ ended: true, status: "succeeded", connection: "closed" });
  });
});
