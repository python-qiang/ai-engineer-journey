import type { Root } from "hast";
import { describe, expect, it } from "vitest";

import { rehypeEvidence } from "./rehypeEvidence";

const text = (value: string) => ({ type: "text" as const, value });
const el = (tagName: string, children: unknown[], properties = {}) =>
  ({ type: "element", tagName, properties, children }) as never;

function run(tree: Root): Root {
  rehypeEvidence({ repoId: "httpx" })(tree);
  return tree;
}

function links(tree: unknown): string[] {
  const out: string[] = [];
  const walk = (n: { tagName?: string; properties?: { href?: string }; children?: unknown[] }) => {
    if (n.tagName === "a" && n.properties?.href) out.push(n.properties.href);
    for (const c of n.children ?? []) walk(c as never);
  };
  walk(tree as never);
  return out;
}

describe("rehypeEvidence", () => {
  it("links file:line and doc paths in text and inline code", () => {
    const tree = run({
      type: "root",
      children: [
        el("p", [text("定义在 httpx/_client.py:879, 见 docs/advanced/timeouts.md。")]),
        el("p", [el("code", [text("httpx/_models.py:12")])]),
      ],
    });
    expect(links(tree)).toEqual([
      "/repos/httpx/source?path=httpx%2F_client.py&line=879#L879",
      "/repos/httpx/source?path=docs%2Fadvanced%2Ftimeouts.md&line=1#L1",
      "/repos/httpx/source?path=httpx%2F_models.py&line=12#L12",
    ]);
  });

  it("leaves fenced code blocks and existing links alone", () => {
    const tree = run({
      type: "root",
      children: [
        el("pre", [el("code", [text("httpx/_client.py:879")])]),
        el("p", [el("a", [text("httpx/_client.py:879")], { href: "https://example.com" })]),
      ],
    });
    expect(links(tree)).toEqual(["https://example.com"]);
  });
});
