import Link from "next/link";
import { notFound } from "next/navigation";

import TaskView from "@/components/TaskView";
import { backendFetch } from "@/lib/backend";
import type { Task } from "@/lib/types";
import type { RenderMode, Transport } from "@/lib/useTaskStream";

export const dynamic = "force-dynamic";

const TRANSPORTS: Transport[] = ["fetch", "eventsource", "direct"];
const RENDERS: RenderMode[] = ["frame", "each"];

export default async function TaskPage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<{ transport?: string; render?: string }>;
}) {
  const { id } = await params;
  const query = await searchParams;
  const r = await backendFetch(`/v1/tasks/${encodeURIComponent(id)}`);
  if (r.status === 404) notFound();
  const task = (await r.json()) as Task;
  // ?transport= / ?render= switch the stream client for the 18b comparisons; the defaults are what ships
  const transport = TRANSPORTS.find((t) => t === query.transport) ?? "fetch";
  const render = RENDERS.find((m) => m === query.render) ?? "frame";
  return (
    <main>
      <p>
        <Link href="/">← 返回</Link>
      </p>
      <h1>任务</h1>
      <p className="question">{task.question}</p>
      <TaskView taskId={task.id} transport={transport} render={render} />
    </main>
  );
}
