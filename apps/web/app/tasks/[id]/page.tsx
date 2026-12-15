import Link from "next/link";
import { notFound } from "next/navigation";

import TaskView from "@/components/TaskView";
import { backendFetch, backendTry } from "@/lib/backend";
import type { Task } from "@/lib/types";
import type { RenderMode, Transport } from "@/lib/useTaskStream";
import type { MarkdownEngine } from "@/components/Markdown";

export const dynamic = "force-dynamic";

const TRANSPORTS: Transport[] = ["fetch", "eventsource", "direct"];
const RENDERS: RenderMode[] = ["frame", "each"];
const ENGINES: MarkdownEngine[] = ["react-markdown", "streamdown", "react-markdown-default", "streamdown-default"];

export default async function TaskPage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<{ transport?: string; render?: string; md?: string }>;
}) {
  const { id } = await params;
  const query = await searchParams;
  const r = await backendFetch(`/v1/tasks/${encodeURIComponent(id)}`);
  if (r.status === 404) notFound();
  if (!r.ok) {
    return (
      <main>
        <h1>任务</h1>
        <p role="alert" className="error">
          {r.status === 429 ? "请求太频繁, 过几秒刷新一下" : `后端暂时不可用(HTTP ${r.status}), 稍后刷新`}
        </p>
      </main>
    );
  }
  const task = (await r.json()) as Task;
  // versions come from the server: regenerate / edit created tasks with parent_id = the task they replace
  const listed = await backendTry<Task[]>("/v1/tasks?limit=200");
  const all = "data" in listed ? listed.data : []; // versions are optional: leave them out rather than fail
  const parent = all.find((t) => t.id === task.parent_id);
  const children = all.filter((t) => t.parent_id === task.id).reverse();
  // ?transport= / ?render= switch the stream client for the 18b comparisons; the defaults are what ships
  const transport = TRANSPORTS.find((t) => t === query.transport) ?? "fetch";
  const render = RENDERS.find((m) => m === query.render) ?? "frame";
  const engine = ENGINES.find((m) => m === query.md) ?? "react-markdown";
  return (
    <main>
      <p>
        <Link href="/">← 返回</Link>
      </p>
      <h1>任务</h1>
      <p className="question">{task.question}</p>
      {(parent || children.length > 0) && (
        <nav aria-label="版本">
          <ul className="versions">
            {parent && (
              <li>
                上一版: <Link href={`/tasks/${parent.id}`}>{parent.question}</Link>{" "}
                <span className="meta">{parent.status}</span>
              </li>
            )}
            {children.map((c) => (
              <li key={c.id}>
                新版本: <Link href={`/tasks/${c.id}`}>{c.question}</Link> <span className="meta">{c.status}</span>
              </li>
            ))}
          </ul>
        </nav>
      )}
      <TaskView key={task.id} task={task} transport={transport} render={render} engine={engine} />
    </main>
  );
}
