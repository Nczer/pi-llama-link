/**
 * prefill.ts: chunk parsing, significance thresholds, the state machine
 * (tracking / clear), and formatting.
 */
import { describe, it, expect } from "vitest";
import {
  readProgress,
  isGenerationStart,
  freshPrefillState,
  handleChunk,
  formatPrefill,
  fmt,
  startPrefillWatch,
  onPrefillChunk,
  stopPrefillWatch,
  SIGNIFICANT_TOKENS,
  SIGNIFICANT_MS,
} from "../prefill";

const progress = (processed: number, total: number, time_ms: number, cache = 0) => ({
  choices: [{ delta: { role: "assistant", content: null } }],
  prompt_progress: { total, cache, processed, time_ms },
});

describe("readProgress", () => {
  it("reads a valid prompt_progress object", () => {
    expect(readProgress({ prompt_progress: { total: 10, cache: 4, processed: 7, time_ms: 12 } }))
      .toEqual({ total: 10, cache: 4, processed: 7, time_ms: 12 });
  });

  it("defaults missing cache/processed/time_ms to 0", () => {
    expect(readProgress({ prompt_progress: { total: 10 } }))
      .toEqual({ total: 10, cache: 0, processed: 0, time_ms: 0 });
  });

  it("rejects missing, non-object, or non-numeric total", () => {
    expect(readProgress({})).toBeUndefined();
    expect(readProgress({ prompt_progress: null })).toBeUndefined();
    expect(readProgress({ prompt_progress: { total: "10" } })).toBeUndefined();
  });
});

describe("isGenerationStart", () => {
  it("detects content, tool_calls, and reasoning deltas", () => {
    expect(isGenerationStart({ choices: [{ delta: { content: "x" } }] })).toBe(true);
    expect(isGenerationStart({ choices: [{ delta: { tool_calls: [{}] } }] })).toBe(true);
    expect(isGenerationStart({ choices: [{ delta: { reasoning_content: "x" } }] })).toBe(true);
    expect(isGenerationStart({ choices: [{ delta: { reasoning: "x" } }] })).toBe(true);
  });

  it("finish_reason is a start even without a delta", () => {
    expect(isGenerationStart({ choices: [{ finish_reason: "stop" }] })).toBe(true);
  });

  it("is not a start for progress-style chunks (content null) or empty chunks", () => {
    expect(isGenerationStart({ choices: [{ delta: { role: "assistant", content: null } }] })).toBe(false);
    expect(isGenerationStart({ choices: [{ delta: { content: "" } }] })).toBe(false);
    expect(isGenerationStart({})).toBe(false);
    expect(isGenerationStart(undefined)).toBe(false);
  });
});

describe("handleChunk significance", () => {
  it("tracks at once when the uncached total exceeds the token threshold", () => {
    const s = freshPrefillState();
    const total = SIGNIFICANT_TOKENS + 1;
    expect(handleChunk(s, progress(0, total, 0), 0)).toBe("render");
  });

  it("ignores small prefills until the time threshold passes", () => {
    const s = freshPrefillState();
    expect(handleChunk(s, progress(0, 100, 0), 0)).toBe("none");
    expect(handleChunk(s, progress(50, 100, 100), SIGNIFICANT_MS - 1)).toBe("none");
    expect(handleChunk(s, progress(60, 100, 200), SIGNIFICANT_MS + 1)).toBe("render");
  });

  it("cached tokens do not count toward the token threshold", () => {
    const s = freshPrefillState();
    // total is large but nearly all cached → uncached total is small
    expect(handleChunk(s, progress(0, 10000, 0, 10000 - 100), 0)).toBe("none");
  });
});

describe("handleChunk progress", () => {
  it("measures against the uncached remainder and clamps to 1", () => {
    const s = freshPrefillState();
    const total = SIGNIFICANT_TOKENS + 1;
    handleChunk(s, progress(0, total, 0, 500), 0); // 525 uncached → time-gated
    expect(handleChunk(s, progress(760, total, 100, 500), SIGNIFICANT_MS + 1)).toBe("render");
    expect(s.pct).toBeCloseTo((760 - 500) / (total - 500));
    expect(handleChunk(s, progress(1500, total, 200, 500), SIGNIFICANT_MS + 101)).toBe("render");
    expect(s.pct).toBe(1);
  });
});

describe("handleChunk clear", () => {
  it("clears at generation start after rendering, then ignores the stream", () => {
    const s = freshPrefillState();
    const total = SIGNIFICANT_TOKENS + 1;
    expect(handleChunk(s, progress(0, total, 0), 0)).toBe("render");
    expect(handleChunk(s, { choices: [{ delta: { content: "hi" } }] }, 50)).toBe("clear");
    expect(handleChunk(s, progress(1, total, 60), 60)).toBe("none");
  });

  it("does not clear when nothing was rendered", () => {
    const s = freshPrefillState();
    expect(handleChunk(s, progress(0, 100, 0), 0)).toBe("none");
    expect(handleChunk(s, { choices: [{ delta: { content: "hi" } }] }, 50)).toBe("none");
  });
});

describe("formatPrefill", () => {
  const theme = { fg: (_c: string, s: string) => s };

  it("renders the status-bar line in house style (dim · accent verb dim detail)", () => {
    const s = freshPrefillState();
    handleChunk(s, progress(0, 2000, 0), 0);
    handleChunk(s, progress(1000, 2000, 1000), 1000);
    expect(formatPrefill(s, theme)).toBe("· Prefill 50% 1.0k/2.0k");
  });

  it("tracks processed/total as prefill advances", () => {
    const s = freshPrefillState();
    handleChunk(s, progress(0, 4000, 0), 0);
    expect(formatPrefill(s, theme)).toBe("· Prefill 0% 0/4.0k");
    handleChunk(s, progress(3000, 4000, 1000), 1000);
    expect(formatPrefill(s, theme)).toBe("· Prefill 75% 3.0k/4.0k");
  });

  it("keeps the theme receiver (pi's Theme.fg reads this.* internally)", () => {
    const receiverTheme = {
      tokenAnsi: (_token: string) => (s: string) => s,
      fg(token: string, s: string) { return this.tokenAnsi(token)(s); },
    };
    const s = freshPrefillState();
    handleChunk(s, progress(1000, 2000, 1000), 1000);
    expect(formatPrefill(s, receiverTheme)).toContain("Prefill");
  });
});

describe("fmt", () => {
  it("abbreviates thousands", () => {
    expect(fmt(999)).toBe("999");
    expect(fmt(1410)).toBe("1.4k");
    expect(fmt(27300)).toBe("27.3k");
  });
});

describe("startPrefillWatch", () => {
  it("clears a previously rendered prefill status before starting a new watch", () => {
    const updates: Array<string | undefined> = [];
    const glue = {
      getTheme: () => ({ fg: (_c: string, s: string) => s }),
      set: (_ctx: unknown, text: string | undefined) => { updates.push(text); },
    };
    startPrefillWatch(glue, {});
    onPrefillChunk(progress(500, SIGNIFICANT_TOKENS + 100, 10));
    expect(updates[updates.length - 1]).toContain("Prefill");
    startPrefillWatch(glue, {});
    expect(updates[updates.length - 1]).toBeUndefined();
    stopPrefillWatch();
  });
});
