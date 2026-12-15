"use client";

import ApprovalCard from "@/components/ApprovalCard";
import EvidenceReport from "@/components/EvidenceReport";
import Feedback from "@/components/Feedback";
import Markdown, { type MarkdownEngine } from "@/components/Markdown";
import { stripEvidenceTable } from "@/lib/evidence";
import TaskControls from "@/components/TaskControls";
import type { Task } from "@/lib/types";
import { type RenderMode, type Transport, useTaskStream } from "@/lib/useTaskStream";
import { type TaskState, type TimelineItem, visibleAnswer } from "@/lib/taskReducer";

const STATUS_TEXT: Record<string, string> = {
  pending: "排队中",
  running: "运行中",
  awaiting_input: "等待你的批准",
  cancelling: "正在取消",
  cancelled: "已取消",
  succeeded: "已完成",
  failed: "失败",
  interrupted: "已中断(服务重启后会继续)",
};
const CONNECTION_TEXT: Record<TaskState["connection"], string> = {
  connecting: "连接中",
  open: "已连接",
  reconnecting: "连接断开, 正在重连",
  closed: "",
};

function args(a: Record<string, unknown> | string): string {
  return typeof a === "string" ? a : Object.entries(a).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
}

/** One line for screen readers: what the agent is doing now (announced politely, not token by token). */
function activity(s: TaskState): string {
  if (s.ended) return `任务${STATUS_TEXT[s.status] ?? s.status}`;
  if (s.approval) return "需要你批准一个操作";
  const last = s.timeline.at(-1);
  if (!last) return STATUS_TEXT[s.status] ?? s.status;
  if (last.kind === "tool") return last.status === "running" ? `正在调用 ${last.name}` : `${last.name} 已返回`;
  return last.done ? "模型已回复" : `正在思考(第 ${last.n} 次调用模型)`;
}

function Item({ item }: { item: TimelineItem }) {
  if (item.kind === "model") {
    return (
      <li className="tl-model">
        模型第 {item.n} 次调用{" "}
        {item.done ? (item.toolCalls.length ? `→ 调用 ${item.toolCalls.join(", ")}` : "→ 作答") : "…"}
      </li>
    );
  }
  return (
    <li className={`tl-tool tl-${item.status}`}>
      <code>{item.name}</code>({args(item.args)}) <span className="tl-status">{item.status}</span>
    </li>
  );
}

export default function TaskView({
  task,
  transport,
  render,
  engine,
}: {
  task: Task;
  transport?: Transport;
  render?: RenderMode;
  engine?: MarkdownEngine;
}) {
  const s = useTaskStream(task.id, { transport, render });
  const evidence = s.result?.evidence ?? [];
  // once the evidence table is parsed it is shown as the report; while streaming it stays in the Markdown
  const answer = evidence.length ? stripEvidenceTable(visibleAnswer(s)) : visibleAnswer(s);
  const streaming = !s.ended && !!answer && !s.result;
  return (
    <div className="task" data-status={s.status} data-ended={s.ended} data-last-event={s.lastEventId}>
      <p>
        状态: <span className={`status status-${s.status}`}>{STATUS_TEXT[s.status] ?? s.status}</span>{" "}
        {!s.ended && s.connection === "closed" ? (
          <span className="connection">连接已断开, 不会自动重连(刷新页面可以接着看)</span>
        ) : (
          CONNECTION_TEXT[s.connection] && <span className="connection">{CONNECTION_TEXT[s.connection]}</span>
        )}
      </p>
      <p role="status" aria-live="polite" className="activity">
        {activity(s)}
      </p>
      <TaskControls task={task} ended={s.ended} status={s.status} />
      {s.approval && s.approval.length > 0 && (
        <ApprovalCard key={s.approval[0].id} taskId={task.id} requests={s.approval} />
      )}
      <section aria-labelledby="timeline-title">
        <h2 id="timeline-title">执行过程</h2>
        <ol className="timeline">
          {s.timeline.map((item, i) => (
            <Item key={i} item={item} />
          ))}
        </ol>
      </section>
      {s.failure && (
        <p role="alert" className="error">
          {s.failure.errorType}: {s.failure.detail}
        </p>
      )}
      <section aria-labelledby="answer-title">
        <h2 id="answer-title">回答</h2>
        <div className="answer markdown" aria-busy={streaming}>
          <Markdown text={answer} repoId={task.repo_id ?? ""} engine={engine} />
          {streaming && <span className="cursor" aria-hidden="true" />}
        </div>
        {s.ended && s.status === "cancelled" && answer && <p className="meta">已停止, 上面的回答没有写完。</p>}
      </section>
      {evidence.length > 0 && <EvidenceReport rows={evidence} repoId={task.repo_id ?? ""} />}
      {s.ended && (s.status === "succeeded" || s.status === "failed") && <Feedback taskId={task.id} />}
    </div>
  );
}
