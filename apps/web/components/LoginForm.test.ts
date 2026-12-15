import { describe, expect, it } from "vitest";

import { safeNext } from "./LoginForm";

describe("safeNext", () => {
  it("keeps same-site paths", () => expect(safeNext("/tasks/abc?x=1")).toBe("/tasks/abc?x=1"));
  it("refuses other sites and odd forms", () => {
    for (const bad of ["https://evil.example", "//evil.example", "/\\evil.example", "javascript:alert(1)", ""]) {
      expect(safeNext(bad)).toBe("/");
    }
    expect(safeNext(null)).toBe("/");
  });
});
