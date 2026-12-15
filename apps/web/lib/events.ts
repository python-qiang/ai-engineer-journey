import type { components } from "./api-types";

// The task event stream is not in the OpenAPI document (it only describes request / response bodies), so these
// types are written by hand from codebase_intel/runtime/tasks.py PUBLIC_EVENTS and checked against a recorded run.
export type EvidenceRow = components["schemas"]["EvidenceRow"];
export type Decision = components["schemas"]["Decision"];

export type ActionRequest = { id: string; name: string; args: Record<string, unknown> };

type Payloads = {
  status: { to: string };
  model_start: { node: string };
  model_end: { node: string; tool_calls: string[]; input_tokens: number; output_tokens: number; cached_tokens?: number };
  tool_start: { name: string; args: Record<string, unknown> | string };
  step: {
    node: string;
    messages: number;
    tool_results: { name: string; status: string; preview: string }[];
  };
  token: { node: string; text: string };
  budget_exceeded: { reason?: string };
  cancel_requested: Record<string, never>;
  resume: Record<string, never>;
  failure: { error_type: string; detail: string };
  result: {
    answer: string;
    evidence: EvidenceRow[];
    stop_reason: string | null;
    model_calls: number | null;
    tool_calls: string[];
  };
  interrupt: { requests: { action_requests: ActionRequest[] }[] };
  decision: { decision: Decision[] };
  end: { status: string };
};

export type EventType = keyof Payloads;
export type TaskEvent = {
  [K in EventType]: { id: number; type: K; ts: number } & Payloads[K];
}[EventType];

const KNOWN = new Set<string>([
  "status",
  "model_start",
  "model_end",
  "tool_start",
  "step",
  "token",
  "budget_exceeded",
  "cancel_requested",
  "resume",
  "failure",
  "result",
  "interrupt",
  "decision",
  "end",
]);

/** An SSE message -> a typed event; unknown event names (a newer backend) are dropped, not crashed on. */
export function toTaskEvent(message: { id?: string; event?: string; data?: string }): TaskEvent | null {
  if (!message.event || !KNOWN.has(message.event) || !message.data) return null;
  return { ...JSON.parse(message.data), id: Number(message.id), type: message.event } as TaskEvent;
}
