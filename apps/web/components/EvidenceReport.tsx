"use client";

import Markdown from "@/components/Markdown";
import { CONFIDENCE, LOCATION, overclaimed } from "@/lib/evidence";
import type { EvidenceRow } from "@/lib/events";
import { sourceHref } from "@/lib/rehypeEvidence";

/** The answer's evidence table as structured UI. The rows are data parsed and checked by the backend; the model
 *  only supplied text, it does not decide which components appear (no model-generated UI). */
export default function EvidenceReport({ rows, repoId }: { rows: EvidenceRow[]; repoId: string }) {
  const counts = rows.reduce<Record<string, number>>((acc, r) => {
    acc[r.confidence] = (acc[r.confidence] ?? 0) + 1;
    return acc;
  }, {});
  const flagged = rows.filter(overclaimed).length;
  return (
    <section aria-labelledby="report-title" className="report">
      <h2 id="report-title">证据</h2>
      <p className="meta">
        {(["confirmed", "inferred", "verify", "unknown"] as const)
          .filter((c) => counts[c])
          .map((c) => `${CONFIDENCE[c].label} ${counts[c]}`)
          .join(" · ")}
        {flagged > 0 && <strong className="flag"> · {flagged} 条标为确认但位置核对不上</strong>}
      </p>
      <table>
        <thead>
          <tr>
            <th scope="col">结论</th>
            <th scope="col">证据</th>
            <th scope="col">可信程度</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => {
            const [path, line] = r.location?.split(":") ?? [];
            return (
              <tr key={i} className={overclaimed(r) ? "overclaimed" : undefined}>
                <td>
                  <Markdown text={r.claim} repoId={repoId} />
                </td>
                <td>
                  {r.location && r.location_status !== "missing" ? (
                    <a className="citation" href={sourceHref(repoId, path, Number(line) || 1)}>
                      {r.evidence}
                    </a>
                  ) : (
                    r.evidence
                  )}
                  {r.location_status && (
                    <div className={`check check-${r.location_status}`}>{LOCATION[r.location_status]}</div>
                  )}
                </td>
                <td>
                  <span className={`badge badge-${r.confidence}`}>
                    <span aria-hidden="true">{CONFIDENCE[r.confidence].icon} </span>
                    {CONFIDENCE[r.confidence].label}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
