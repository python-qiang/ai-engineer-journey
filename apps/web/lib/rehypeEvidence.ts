import type { Element, ElementContent, Root } from "hast";
import { SKIP, visit } from "unist-util-visit";

// file:line in an answer (httpx/_client.py:879) and doc paths (docs/advanced/timeouts.md) become links to the
// source viewer. Text in links and in fenced code blocks is left alone; inline code is linked too (models often
// write `httpx/_client.py:879`).
export const CITATION = /\b((?:[A-Za-z_][\w-]*\/)+[\w-]+\.py):(\d+)\b|\b((?:docs\/[\w./-]+|CHANGELOG)\.md)\b/g;

export function sourceHref(repoId: string, path: string, line: number): string {
  return `/repos/${encodeURIComponent(repoId)}/source?path=${encodeURIComponent(path)}&line=${line}#L${line}`;
}

function split(text: string, repoId: string): ElementContent[] | null {
  const out: ElementContent[] = [];
  let last = 0;
  for (const m of text.matchAll(CITATION)) {
    const [whole, py, line, doc] = m;
    if (m.index > last) out.push({ type: "text", value: text.slice(last, m.index) });
    out.push({
      type: "element",
      tagName: "a",
      properties: { href: sourceHref(repoId, py ?? doc, py ? Number(line) : 1), className: ["citation"] },
      children: [{ type: "text", value: whole }],
    });
    last = m.index + whole.length;
  }
  if (!out.length) return null;
  if (last < text.length) out.push({ type: "text", value: text.slice(last) });
  return out;
}

export function rehypeEvidence({ repoId }: { repoId: string }) {
  return (tree: Root) => {
    visit(tree, "element", (node: Element) => {
      if (node.tagName === "pre" || node.tagName === "a") return SKIP;
      node.children = node.children.flatMap((child) =>
        child.type === "text" ? (split(child.value, repoId) ?? [child]) : [child],
      );
    });
  };
}
