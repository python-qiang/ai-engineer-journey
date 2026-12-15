import type { ActionRequest, EvidenceRow, TaskEvent } from "./events";

export type ToolItem = {
  kind: "tool";
  name: string;
  args: Record<string, unknown> | string;
  status: "running" | "success" | "error";
  preview?: string;
};
export type ModelItem = {
  kind: "model";
  n: number;
  done: boolean;
  text: string;
  toolCalls: string[];
  tokens: number;
};
export type TimelineItem = ModelItem | ToolItem;

export type Connection = "connecting" | "open" | "reconnecting" | "closed";

export type TaskState = {
  status: string;
  lastEventId: number;
  timeline: TimelineItem[];
  result: { answer: string; evidence: EvidenceRow[]; stopReason: string | null } | null;
  failure: { errorType: string; detail: string } | null;
  approval: ActionRequest[] | null;
  ended: boolean;
  connection: Connection;
  modelCalls: number;
  tokens: number;
};

export const initialState: TaskState = {
  status: "pending",
  lastEventId: 0,
  timeline: [],
  result: null,
  failure: null,
  approval: null,
  ended: false,
  connection: "connecting",
  modelCalls: 0,
  tokens: 0,
};

export type Action = { kind: "events"; events: TaskEvent[] } | { kind: "connection"; state: Connection };

function lastModel(timeline: TimelineItem[]): ModelItem | undefined {
  for (let i = timeline.length - 1; i >= 0; i--) {
    const item = timeline[i];
    if (item.kind === "model") return item;
  }
  return undefined;
}

/** One event applied to a draft (the reducer copies the state once per batch, not once per event). */
function apply(s: TaskState, e: TaskEvent) {
  if (e.id <= s.lastEventId) return; // replayed after a reconnect
  s.lastEventId = e.id;
  switch (e.type) {
    case "status":
      s.status = e.to;
      if (e.to !== "awaiting_input") s.approval = null;
      break;
    case "model_start":
      s.modelCalls += 1;
      s.timeline.push({ kind: "model", n: s.modelCalls, done: false, text: "", toolCalls: [], tokens: 0 });
      break;
    case "token": {
      const m = lastModel(s.timeline);
      if (m && !m.done) m.text += e.text;
      break;
    }
    case "model_end": {
      const m = lastModel(s.timeline);
      if (m) {
        m.done = true;
        m.toolCalls = e.tool_calls;
        m.tokens = e.input_tokens + e.output_tokens;
      }
      s.tokens += e.input_tokens + e.output_tokens;
      break;
    }
    case "tool_start":
      s.timeline.push({ kind: "tool", name: e.name, args: e.args, status: "running" });
      break;
    case "step":
      for (const r of e.tool_results) {
        const t = s.timeline.find(
          (i): i is ToolItem => i.kind === "tool" && i.status === "running" && i.name === r.name,
        );
        if (t) {
          t.status = r.status === "error" ? "error" : "success";
          t.preview = r.preview;
        }
      }
      break;
    case "interrupt":
      s.approval = e.requests.flatMap((r) => r.action_requests);
      break;
    case "decision":
      s.approval = null;
      break;
    case "failure":
      s.failure = { errorType: e.error_type, detail: e.detail };
      break;
    case "result":
      s.result = { answer: e.answer, evidence: e.evidence, stopReason: e.stop_reason };
      break;
    case "end":
      s.status = e.status;
      s.ended = true;
      break;
  }
}

function clone(s: TaskState): TaskState {
  return {
    ...s,
    timeline: s.timeline.map((i) => (i.kind === "model" ? { ...i, toolCalls: [...i.toolCalls] } : { ...i })),
  };
}

export function taskReducer(state: TaskState, action: Action): TaskState {
  if (action.kind === "connection") {
    return state.connection === action.state ? state : { ...state, connection: action.state };
  }
  const fresh = action.events.filter((e) => e.id > state.lastEventId);
  if (!fresh.length) return state;
  const s = clone(state);
  for (const e of fresh) apply(s, e);
  if (s.ended) s.connection = "closed";
  return s;
}

/** The text to show while streaming: the final answer once known, else what the current model call has said. */
export function visibleAnswer(s: TaskState): string {
  // a cancelled run has an empty result: keep showing what had streamed (the page marks it as stopped)
  if (s.result?.answer) return s.result.answer;
  const m = lastModel(s.timeline);
  return m && !m.toolCalls.length ? m.text : "";
}
