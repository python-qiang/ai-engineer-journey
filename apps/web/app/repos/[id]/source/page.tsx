import Link from "next/link";

import { backendFetch } from "@/lib/backend";
import type { components } from "@/lib/api-types";

export const dynamic = "force-dynamic";

type Snippet = components["schemas"]["SourceSnippet"];

export default async function SourcePage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<{ path?: string; line?: string }>;
}) {
  const { id } = await params;
  const { path = "", line = "1" } = await searchParams;
  const query = new URLSearchParams({ path, line: String(Number(line) || 1) });
  const r = await backendFetch(`/v1/repos/${encodeURIComponent(id)}/source?${query}`);
  if (!r.ok) {
    return (
      <main>
        <h1>源码</h1>
        <p role="alert" className="error">
          找不到 {path}:{line}(证据里的位置可能写错了, 这本身也是一条需要验证的信号)
        </p>
      </main>
    );
  }
  const s = (await r.json()) as Snippet;
  return (
    <main>
      <p>
        <Link href="/">← 返回</Link>
      </p>
      <h1>
        <code>
          {s.path}:{s.line}
        </code>
      </h1>
      <p className="meta">
        第 {s.start}-{s.end} 行, 共 {s.total_lines} 行
      </p>
      <div className="source" role="region" aria-label={`${s.path} 第 ${s.start} 到 ${s.end} 行`}>
        {s.lines.map((text, i) => {
          const n = s.start + i;
          return (
            <div key={n} id={`L${n}`} className={n === s.line ? "target" : undefined}>
              <span className="ln">{n}</span>
              {text}
            </div>
          );
        })}
      </div>
    </main>
  );
}
