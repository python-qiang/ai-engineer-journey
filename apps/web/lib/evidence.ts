import type { EvidenceRow } from "./events";

/** The answer without its evidence table (the table is shown as the report component instead).
 *  Mirrors the backend parser: a Markdown table whose header row has a 可信 (confidence) column. */
export function stripEvidenceTable(markdown: string): string {
  const lines = markdown.split("\n");
  const out: string[] = [];
  for (let i = 0; i < lines.length; i++) {
    const header = lines[i].trim();
    if (header.startsWith("|") && header.includes("可信") && /^\|?\s*:?-{2,}/.test(lines[i + 1]?.trim() ?? "")) {
      while (i < lines.length && lines[i].trim().startsWith("|")) i++;
      i--;
      continue;
    }
    out.push(lines[i]);
  }
  return out.join("\n").trimEnd();
}

export const CONFIDENCE: Record<EvidenceRow["confidence"], { label: string; icon: string }> = {
  confirmed: { label: "确认", icon: "✓" },
  inferred: { label: "推测", icon: "≈" },
  verify: { label: "需要验证", icon: "?" },
  unknown: { label: "未标注", icon: "·" },
};

export const LOCATION: Record<string, string> = {
  definition: "定义位置已核对",
  line: "这一行不是定义(可能是调用处)",
  doc: "文档已核对",
  missing: "位置不存在",
};

/** A row whose label claims more than the server could verify. */
export function overclaimed(row: EvidenceRow): boolean {
  return row.confidence === "confirmed" && (row.location_status === "missing" || row.location_status === "line");
}
