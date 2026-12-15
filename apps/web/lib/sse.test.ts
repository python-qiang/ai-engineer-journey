import { describe, expect, it } from "vitest";

import { SseParser } from "./sse";

const WIRE = 'id: 1\nevent: status\ndata: {"to":"running"}\n\n: ping\n\nid: 2\nevent: token\ndata: {"text":"a"}\n\n';

describe("SseParser", () => {
  it("parses whole messages and skips comments", () => {
    const out = new SseParser().feed(WIRE);
    expect(out).toEqual([
      { id: "1", event: "status", data: '{"to":"running"}' },
      { id: "2", event: "token", data: '{"text":"a"}' },
    ]);
  });

  it("gives the same result however the bytes are split", () => {
    const whole = new SseParser().feed(WIRE);
    for (let size = 1; size <= 7; size++) {
      const p = new SseParser();
      const got = [];
      for (let i = 0; i < WIRE.length; i += size) got.push(...p.feed(WIRE.slice(i, i + size)));
      expect(got).toEqual(whole);
    }
  });

  it("handles CRLF, a CR split from its LF, and multi-line data", () => {
    const p = new SseParser();
    const got = [...p.feed("event: x\r\ndata: a\r"), ...p.feed("\ndata: b\r\n\r\n")];
    expect(got).toEqual([{ event: "x", data: "a\nb" }]);
  });

  it("keeps a partial message until it is complete", () => {
    const p = new SseParser();
    expect(p.feed("id: 9\nevent: end\ndata: {}")).toEqual([]);
    expect(p.feed("\n\n")).toEqual([{ id: "9", event: "end", data: "{}" }]);
  });
});
