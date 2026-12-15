import { describe, expect, it } from "vitest";

import { stripEvidenceTable } from "./evidence";

describe("stripEvidenceTable", () => {
  it("removes the table with a 可信 column and keeps other tables", () => {
    const md = [
      "结论在前。",
      "",
      "| 方法 | 跳数 |",
      "|---|---|",
      "| send | 1 |",
      "",
      "| 结论 | 证据 | 可信程度 |",
      "|---|---|---|",
      "| a | httpx/_client.py:1 | 确认 |",
      "",
      "以上。",
    ].join("\n");
    const out = stripEvidenceTable(md);
    expect(out).toContain("| send | 1 |");
    expect(out).not.toContain("可信程度");
    expect(out).toContain("以上。");
  });

  it("leaves a line that merely mentions 可信 alone", () => {
    expect(stripEvidenceTable("| 可信程度说明见下 |\n正文")).toContain("可信程度说明");
  });
});
