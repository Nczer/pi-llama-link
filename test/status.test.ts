/**
 * status.ts: formatters and buildStatusLines (with an injected
 * ServerInfo[] — no live server needed).
 */
import { describe, it, expect } from "vitest";
import http from "node:http";
import {
  buildStatusLines,
  buildBorderDynamic,
  formatParams,
  formatBytes,
  formatMetrics,
} from "../status";
import type { ServerInfo } from "../server";

const theme: any = { fg: (_c: string, s: string) => s, bold: (s: string) => s };

describe("formatParams", () => {
  it("B/M/K/abs units and missing value", () => {
    expect(formatParams(undefined)).toBe("?");
    expect(formatParams(12_000_000_000)).toBe("12.0B");
    expect(formatParams(7_500_000)).toBe("7.5M");
    expect(formatParams(24_000)).toBe("24K");
    expect(formatParams(512)).toBe("512");
  });
});

describe("formatBytes", () => {
  it("GB/MB/KB and missing value", () => {
    expect(formatBytes(undefined)).toBe("?");
    expect(formatBytes(3 * 1_073_741_824)).toBe("3.0 GB");
    expect(formatBytes(512 * 1_048_576)).toBe("512 MB");
    expect(formatBytes(512 * 1024)).toBe("512 KB");
  });
});

describe("formatMetrics", () => {
  it("only renders non-null values, queue only when > 0", () => {
    expect(
      formatMetrics({
        kv_cache_usage_ratio: 0.42,
        kv_cache_tokens: 1234,
        prompt_tokens_per_second: 1500.5,
        predicted_tokens_per_second: 42.5,
        requests_processing: 2,
        requests_deferred: 0,
      }),
    ).toEqual(["KV Cache: 42.0%", "1,234 cached", "Gen: 42.5 tok/s", "Prefill: 1500.5 tok/s", "2 processing"]);
  });
  it("all null → empty", () => {
    expect(
      formatMetrics({
        kv_cache_usage_ratio: null,
        kv_cache_tokens: null,
        prompt_tokens_per_second: null,
        predicted_tokens_per_second: null,
        requests_processing: null,
        requests_deferred: null,
      }),
    ).toEqual([]);
  });
});

describe("buildBorderDynamic", () => {
  it("wraps lines, --- becomes a divider, width-pads", () => {
    const out = buildBorderDynamic(theme, ["hello", "---", "", "x"], 12);
    const hr10 = "─".repeat(10);
    expect(out[0]).toBe(`╭${hr10}╮`);
    expect(out[1]).toContain("hello");
    expect(out[2]).toBe("│" + hr10 + "│"); // divider
    expect(out[5]).toBe(`╰${hr10}╯`);
    // every row is exactly boxWidth columns (visible width)
    for (const line of out) expect(line.length).toBe(12);
  });
});

describe("buildStatusLines", () => {
  const routerServer: ServerInfo = {
    server: { id: "local-1", name: "Local 1 (127.0.0.1:8080)", url: "http://127.0.0.1:1" },
    ready: true,
    mode: "router",
    models: [
      {
        id: "real-1",
        aliases: ["short"],
        status: { value: "loaded", args: ["--ctx-size", "1024"] },
        architecture: { input_modalities: ["text", "image"] },
      },
      {
        id: "org/cache-entry",
        status: { value: "unloaded", args: ["--hf-repo", "org/cache-entry"] }, // auto-exposed — filtered
      },
    ],
  };
  const offlineServer: ServerInfo = {
    server: { id: "local-2", name: "Local 2 (r:1)", url: "http://r:1" },
    ready: false,
    models: [],
  };

  it("lists loaded models (alias name, ctx, active marker) and the model catalog", async () => {
    const lines = await buildStatusLines({ id: "short", provider: "local-1" } as any, [
      routerServer,
      offlineServer,
    ]);
    expect(lines[0]).toBe("Local 1 (127.0.0.1:8080)");
    expect(lines[1]).toBe("  🟢 short (loaded) ✓ active");
    expect(lines[2]).toBe("     Context: 1,024 tokens · Input: text, image");
    // auto-exposed cache entry is filtered from the catalog
    expect(lines.filter((l) => l.includes("org/cache-entry"))).toHaveLength(0);
    expect(lines.some((l) => l === "    🟢 short ← active")).toBe(true);
    // offline server rendered last
    expect(lines[lines.length - 2]).toBe("");
    expect(lines[lines.length - 1]).toBe("Local 2 (r:1) — ⬛ offline");
  });

  it("sampling line goes under the active model only", async () => {
    const lines = await buildStatusLines({ id: "short", provider: "local-1" } as any, [routerServer], "Sampling [off]: temp 0.80 · top_k 40");
    expect(lines[3]).toBe("     Sampling [off]: temp 0.80 · top_k 40");
    expect(lines.filter((l) => l.includes("Sampling [")).length).toBe(1);
  });

  it("non-llama current model → no active markers, no sampling line", async () => {
    const lines = await buildStatusLines({ id: "gpt", provider: "other" } as any, [routerServer], "Sampling [off]: temp 0.80");
    expect(lines.some((l) => l.includes("Sampling ["))).toBe(false);

    expect(lines.some((l) => l.includes("✓ active"))).toBe(false);
    expect(lines.some((l) => l.includes("← active"))).toBe(false);
  });

  it("a Strata server gets the VRAM it keeps for other programs, under the server", async () => {
    const stub = http.createServer((req, res) => {
      res.setHeader("content-type", "application/json");
      if (req.url === "/health") res.end(JSON.stringify({ status: "ok", model: "one", loaded: true }));
      else if (req.url === "/models") res.end(JSON.stringify({ data: [] }));
      else if (req.url === "/v1/status")
        res.end(JSON.stringify({ loaded: true, vram: { reserve_mib: 6144, expert_slots: 3397, expert_slots_full: 8042, expert_cache_mib: 6656, expert_cache_full_mib: 15614, vram_free_mib: 7727, elastic: true } }));
      else { res.statusCode = 404; res.end(); }
    });
    await new Promise<void>((r) => stub.listen(0, "127.0.0.1", r));
    try {
      const lines = await buildStatusLines(undefined, [
        {
          server: { id: "local-strata", name: "Strata", url: `http://127.0.0.1:${(stub.address() as any).port}` },
          ready: true,
          mode: "single",
          models: [],
        },
      ]);
      expect(lines[1]).toBe("  VRAM: keeps 6144 MiB free · expert cache 3397/8042 slots (6.5/15.2 GiB) · 7727 MiB free on the card");
    } finally {
      await new Promise<void>((r) => stub.close(() => r()));
    }
  });

  it("empty single-mode server → No model loaded", async () => {
    // A ready-but-empty server is reachable in production; /props must
    // answer, so use a live stub instead of an unreachable URL.
    const server = http.createServer((_req, res) => {
      res.setHeader("content-type", "application/json");
      if (_req.url === "/props") res.end(JSON.stringify({ is_sleeping: false }));
      else if (_req.url === "/models") res.end(JSON.stringify({ models: [], data: [] }));
      else { res.statusCode = 404; res.end(); }
    });
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    try {
      const lines = await buildStatusLines(undefined, [
        {
          server: { id: "local-1", name: "Local", url: `http://127.0.0.1:${(server.address() as any).port}` },
          ready: true,
          mode: "single",
          models: [],
        },
      ]);
      expect(lines).toEqual(["Local", "  ⚪ No model loaded"]);
    } finally {
      await new Promise<void>((r) => server.close(() => r()));
    }
  });
});
