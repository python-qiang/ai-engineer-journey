import Link from "next/link";
import { notFound } from "next/navigation";

import { backendFetch } from "@/lib/backend";
import type { Task } from "@/lib/types";

export const dynamic = "force-dynamic";

export default async function TaskPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const r = await backendFetch(`/v1/tasks/${encodeURIComponent(id)}`);
  if (r.status === 404) notFound();
  const task = (await r.json()) as Task;
  return (
    <main>
      <p>
        <Link href="/">← 返回</Link>
      </p>
      <h1>任务</h1>
      <p className="question">{task.question}</p>
      <p>
        状态: <span className={`status status-${task.status}`}>{task.status}</span>
      </p>
    </main>
  );
}
