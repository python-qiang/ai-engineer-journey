import { describe, expect, it } from "vitest";

import { checkDiffFile } from "./DiffUpload";

const DIFF = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n";

describe("checkDiffFile", () => {
  it("accepts a patch", () => expect(checkDiffFile("c.patch", DIFF.length, DIFF)).toBeNull());
  it("rejects other suffixes, big files and non-diffs", () => {
    expect(checkDiffFile("c.exe", 10, DIFF)).toContain("只接受");
    expect(checkDiffFile("c.diff", 70_000, DIFF)).toContain("超过");
    expect(checkDiffFile("c.diff", 10, "hello")).toContain("不像");
  });
});
