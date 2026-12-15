import Link from "next/link";

import AskForm from "@/components/AskForm";
import { backendJson } from "@/lib/backend";
import type { Repo, Task } from "@/lib/types";

export const dynamic = "force-dynamic";

export default async function Home() {
  // a server component: it calls the backend directly (no BFF hop), the key never leaves the server
  const [repos, tasks] = await Promise.all([
    backendJson<Repo[]>("/v1/repos"),
    backendJson<Task[]>("/v1/tasks?limit=20"),
  ]);
  return (
    <main>
      <h1>Codebase Intelligence</h1>
      <p className="lead">问代码库的问题, 得到带证据(文件:行号 / 文档出处)和可信程度的回答。</p>
      <section aria-labelledby="repos-title">
        <h2 id="repos-title">仓库</h2>
        <ul className="repos">
          {repos.map((r) => (
            <li key={r.id}>
              <strong>{r.label}</strong> <span className={`status status-${r.status}`}>{r.status}</span>
            </li>
          ))}
        </ul>
      </section>
      <section aria-labelledby="ask-title">
        <h2 id="ask-title">提问</h2>
        <AskForm repos={repos} />
      </section>
      <section aria-labelledby="history-title">
        <h2 id="history-title">最近的任务</h2>
        {tasks.length === 0 ? (
          <p className="meta">还没有任务</p>
        ) : (
          <ul className="history">
            {tasks.map((t) => (
              <li key={t.id}>
                <Link href={`/tasks/${t.id}`}>{t.question}</Link>{" "}
                <span className={`status status-${t.status}`}>{t.status}</span>
                {t.parent_id && <span className="meta"> (新版本)</span>}
              </li>
            ))}
          </ul>
        )}
      </section>
    </main>
  );
}
