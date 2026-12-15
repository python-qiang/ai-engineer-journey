export type SseMessage = { id?: string; event?: string; data?: string; retry?: number };

/**
 * Incremental SSE parser (the WHATWG event-stream format): feed it decoded text chunks as they arrive.
 * A chunk may end in the middle of a line or of a message; lines end in \n, \r\n or \r; a blank line ends a message;
 * lines starting with ":" are comments (the server's keep-alive pings); several data lines are joined with \n.
 */
export class SseParser {
  private buffer = "";
  private current: SseMessage = {};
  private data: string[] = [];

  feed(chunk: string): SseMessage[] {
    this.buffer += chunk;
    const out: SseMessage[] = [];
    let match: RegExpExecArray | null;
    const lineEnd = /\r\n|\r|\n/g;
    let start = 0;
    while ((match = lineEnd.exec(this.buffer)) !== null) {
      // a lone \r at the very end may be the first half of \r\n: wait for the next chunk
      if (match[0] === "\r" && match.index === this.buffer.length - 1) break;
      this.line(this.buffer.slice(start, match.index), out);
      start = match.index + match[0].length;
    }
    this.buffer = this.buffer.slice(start);
    return out;
  }

  private line(line: string, out: SseMessage[]) {
    if (line === "") {
      if (this.data.length || this.current.event) {
        out.push({ ...this.current, data: this.data.join("\n") });
      }
      this.current = {};
      this.data = [];
      return;
    }
    if (line.startsWith(":")) return;
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "data") this.data.push(value);
    else if (field === "event") this.current.event = value;
    else if (field === "id") this.current.id = value;
    else if (field === "retry" && /^\d+$/.test(value)) this.current.retry = Number(value);
  }
}
