"use client";

import { useEffect, useReducer, useRef } from "react";

import { type TaskEvent, toTaskEvent } from "./events";
import { SseParser } from "./sse";
import { initialState, taskReducer } from "./taskReducer";

/** fetch: fetch + ReadableStream through the BFF, reconnect by hand with Last-Event-ID (the default).
 *  eventsource: the browser's EventSource through the BFF (reconnects and sends Last-Event-ID by itself).
 *  direct: EventSource straight to the backend with a 60-second stream token (the week 17 design, for comparison). */
export type Transport = "fetch" | "eventsource" | "direct";
/** frame: events are applied once per animation frame; each: one React update per event (for comparison). */
export type RenderMode = "frame" | "each";

declare global {
  interface Window {
    __taskRenders?: number;
    __taskReconnects?: number;
  }
}

const BACKOFF_MS = [500, 1000, 2000, 4000, 5000];

export function useTaskStream(
  taskId: string,
  { transport = "fetch", render = "frame" }: { transport?: Transport; render?: RenderMode } = {},
) {
  const [state, dispatch] = useReducer(taskReducer, initialState);
  const lastId = useRef(0);
  const ended = useRef(false);

  useEffect(() => {
    const abort = new AbortController();
    let queue: TaskEvent[] = [];
    let frame = 0;
    let attempts = 0;
    let source: EventSource | null = null;

    const flush = () => {
      frame = 0;
      if (!queue.length) return;
      const batch = queue;
      queue = [];
      dispatch({ kind: "events", events: batch });
    };
    const push = (e: TaskEvent | null) => {
      if (!e) return;
      lastId.current = Math.max(lastId.current, e.id);
      if (e.type === "end") ended.current = true;
      queue.push(e);
      if (render === "each") flush();
      else if (!frame) frame = requestAnimationFrame(flush);
    };

    async function viaFetch() {
      while (!abort.signal.aborted && !ended.current) {
        dispatch({ kind: "connection", state: attempts ? "reconnecting" : "connecting" });
        try {
          const r = await fetch(`/api/v1/tasks/${taskId}/events`, {
            headers: lastId.current ? { "Last-Event-ID": String(lastId.current) } : {},
            signal: abort.signal,
          });
          if (r.status === 404) {
            dispatch({ kind: "connection", state: "closed" });
            return;
          }
          if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
          dispatch({ kind: "connection", state: "open" });
          attempts = 0;
          const parser = new SseParser();
          const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
          for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            for (const m of parser.feed(value)) push(toTaskEvent(m));
          }
        } catch {
          if (abort.signal.aborted) return;
        }
        if (ended.current) break;
        window.__taskReconnects = (window.__taskReconnects ?? 0) + 1;
        await new Promise((ok) => setTimeout(ok, BACKOFF_MS[Math.min(attempts++, BACKOFF_MS.length - 1)]));
      }
      flush();
    }

    async function viaEventSource(direct: boolean) {
      let url = `/api/v1/tasks/${taskId}/events`;
      if (direct) {
        const r = await fetch(`/api/v1/tasks/${taskId}/stream-token`, { method: "POST" });
        const { token } = (await r.json()) as { token: string };
        url = `${process.env.NEXT_PUBLIC_BACKEND_URL}/v1/tasks/${taskId}/events?stream_token=${token}`;
      }
      if (abort.signal.aborted) return;
      source = new EventSource(url);
      const names = ["status", "model_start", "model_end", "tool_start", "step", "token", "failure"];
      names.push("result", "interrupt", "decision", "cancel_requested", "resume", "budget_exceeded", "end");
      for (const name of names) {
        source.addEventListener(name, (m) => {
          push(toTaskEvent({ id: m.lastEventId, event: name, data: m.data }));
          if (name === "end") source?.close();
        });
      }
      source.onopen = () => dispatch({ kind: "connection", state: "open" });
      source.onerror = () => {
        // CONNECTING: the browser retries by itself; CLOSED: it gave up (a non-200 answer, e.g. an expired token)
        if (ended.current) return;
        window.__taskReconnects = (window.__taskReconnects ?? 0) + 1;
        dispatch({
          kind: "connection",
          state: source?.readyState === EventSource.CLOSED ? "closed" : "reconnecting",
        });
      };
    }

    if (transport === "fetch") void viaFetch();
    else void viaEventSource(transport === "direct");
    return () => {
      abort.abort();
      source?.close();
      if (frame) cancelAnimationFrame(frame);
    };
  }, [taskId, transport, render]);

  useEffect(() => {
    window.__taskRenders = (window.__taskRenders ?? 0) + 1;
  });

  return state;
}
