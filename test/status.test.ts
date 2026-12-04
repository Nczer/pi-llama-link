/**
 * status.ts: the formatters, statusReport (with an injected ServerInfo[] — no
 * live server needed) and statusSpec (rendered through the kit's renderOverlay,
 * so the box is checked without a TUI).
 */
import { describe, it, expect } from "vitest";
import http from "node:http";
import { visibleWidth } from "@earendil-works/pi-tui";
import {
  statusReport,
  statusSpec,
  formatParams,
  formatBytes,
  formatMetrics,
  versionSpec,
  formatBuild,
  kindLabel,
  STATUS_STATE,
  type BuildRow,
} from "../status";
import { renderOverlay } from "../ui-kit";
import type { ServerInfo } from "../server";

// Identity theme: colors are plain strings, so the rows read as text and
// visibleWidth measures real width. MARK names the role each span was painted
// in, which is what the state colour is for.
const theme: any = { fg: (_c: string, s: string) => s, bold: (s: string) => s };
const mark: any = { fg: (c: string, s: string) => `${c}:${s}`, bold: (s: string) => `b:${s}` };

/** The report as the flat list of lines it used to be, so row assertions stay readable. */
const rows = (r: Awaited<ReturnType<typeof statusReport>>) =>
  r.blocks.flatMap((b) => [b.title, ...b.lines]);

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
        prompt_tokens_per_second: 1500.5,
        predicted_tokens_per_second: 42.5,
        requests_processing: 2,
        requests_deferred: 0,
      }),
    ).toEqual(["Gen: 42.5 tok/s", "Prefill: 1500.5 tok/s", "2 processing"]);
  });
  it("all null → empty", () => {
    expect(
      formatMetrics({
        prompt_tokens_per_second: null,
        predicted_tokens_per_second: null,
        requests_processing: null,
        requests_deferred: null,
      }),
    ).toEqual([]);
  });
});

describe("state glyphs", () => {
  it("are single BMP characters — a box border must not be pushed apart by a wide glyph", () => {
    for (const s of Object.values(STATUS_STATE)) {
      expect([...s.glyph]).toHaveLength(1);
      expect(s.glyph.codePointAt(0)).toBeLessThan(0x2b00); // geometric/shapes blocks, not emoji
      expect(["success", "accent", "dim", "warning", "error", "muted", "text"]).toContain(s.role);
    }
  });
});

describe("statusReport", () => {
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

  it("lists loaded models (alias name, ctx, pi marker) and the model catalog", async () => {
    const r = await statusReport(theme, { id: "short", provider: "local-1" } as any, [
      routerServer,
      offlineServer,
    ]);
    const lines = rows(r);
    expect(lines[0]).toBe("Local 1 (127.0.0.1:8080)");
    expect(lines[1]).toBe("  \u25cf short (loaded) \u2190 pi");
    expect(lines[2]).toBe("     Context: 1,024 tokens \u00b7 Input: text, image");
    // auto-exposed cache entry is filtered from the catalog
    expect(lines.filter((l) => l.includes("org/cache-entry"))).toHaveLength(0);
    expect(lines.some((l) => l === "    \u25cf short \u2190 pi")).toBe(true);
    // offline server keeps its own section, marked where it sits
    expect(lines[lines.length - 1]).toBe("Local 2 (r:1) \u25a2 offline");
    expect(r).toMatchObject({ servers: 2, serversDown: 1, models: 1, loaded: 1, sleeping: false, piModel: "short" });
  });

  it("a slot that refuses its key is not called offline, and says what to edit", async () => {
    const refused: ServerInfo = {
      server: { id: "local-1", name: "Local 1 (r:1)", url: "http://r:1" },
      ready: false,
      needsKey: true,
      models: [],
    };
    const lines = rows(await statusReport(theme, undefined, [refused]));
    expect(lines).toEqual([
      "Local 1 (r:1) \u25a2 no API key",
      '  add or replace the "local-1" entry in auth.json',
    ]);
    // The role is a warning (fixable here), not an error (a server to go start)
    const colored = rows(await statusReport(mark, undefined, [refused]));
    expect(colored[0]).toBe("Local 1 (r:1) warning:\u25a2 no API key");
  });

  it("sampling line goes under the active model only", async () => {
    const r = await statusReport(theme, { id: "short", provider: "local-1" } as any, [routerServer], "Sampling [off]: temp 0.80 \u00b7 top_k 40");
    const lines = rows(r);
    expect(lines[3]).toBe("     Sampling [off]: temp 0.80 \u00b7 top_k 40");
    expect(lines.filter((l) => l.includes("Sampling [")).length).toBe(1);
  });

  it("non-llama current model → no pi markers, no sampling line, no pi in the headline data", async () => {
    const r = await statusReport(theme, { id: "gpt", provider: "other" } as any, [routerServer], "Sampling [off]: temp 0.80");
    const lines = rows(r);
    expect(lines.some((l) => l.includes("Sampling ["))).toBe(false);
    expect(lines.some((l) => l.includes("\u2190 pi"))).toBe(false);
    expect(r.piModel).toBeUndefined();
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
      const r = await statusReport(theme, undefined, [
        {
          server: { id: "local-strata", name: "Strata", url: `http://127.0.0.1:${(stub.address() as any).port}` },
          ready: true,
          mode: "single",
          models: [],
        },
      ]);
      expect(rows(r)[0]).toBe("Strata \u00b7 Strata");
      expect(rows(r)[1]).toBe("  VRAM: 6144 MiB buffer \u00b7 expert cache 3397/8042 slots, 6.5/15.2 GiB \u00b7 7727 MiB free on the card");
    } finally {
      await new Promise<void>((r) => stub.close(() => r()));
    }
  });

  it("a llama.cpp fork with the elastic-VRAM endpoints gets the VRAM line too", async () => {
    // The gate is the answer, not the identity: /health says llama.cpp, /v1/status gives figures.
    const stub = http.createServer((req, res) => {
      res.setHeader("content-type", "application/json");
      if (req.url === "/health") res.end(JSON.stringify({ status: "ok" }));
      else if (req.url === "/models") res.end(JSON.stringify({ data: [] }));
      else if (req.url === "/v1/status")
        res.end(JSON.stringify({
          vram: { reserve_mib: 6144, expert_slots: 3397, expert_slots_full: 8042, expert_cache_mib: 6656, expert_cache_full_mib: 15614, vram_free_mib: 7727, elastic: true },
          gpus: [{ index: 0, name: "NVIDIA GeForce RTX 4090", vram_total_bytes: 24564 * 1_048_576 }],
        }));
      else { res.statusCode = 404; res.end(); }
    });
    await new Promise<void>((r) => stub.listen(0, "127.0.0.1", r));
    try {
      const r = await statusReport(theme, undefined, [
        {
          server: { id: "local-fork", name: "Fork", url: `http://127.0.0.1:${(stub.address() as any).port}` },
          ready: true,
          mode: "single",
          models: [],
        },
      ]);
      expect(rows(r)[0]).toBe("Fork \u00b7 llama.cpp");
      expect(rows(r)[1]).toBe("  VRAM: 6144 MiB buffer \u00b7 expert cache 3397/8042 slots, 6.5/15.2 GiB \u00b7 7727 MiB free on the card");
    } finally {
      await new Promise<void>((r) => stub.close(() => r()));
    }
  });

  it("names the stack behind each endpoint in its section header", async () => {
    // /health is what tells the two apart: Strata names its configured model
    // there, llama-server answers {"status":"ok"}.
    const serve = (health: any) => {
      const srv = http.createServer((req, res) => {
        res.setHeader("content-type", "application/json");
        if (req.url === "/health" && health) res.end(JSON.stringify(health));
        else if (req.url === "/models") res.end(JSON.stringify({ data: [] }));
        else { res.statusCode = 404; res.end(); }
      });
      return new Promise<{ url: string; close: () => Promise<void> }>((r) =>
        srv.listen(0, "127.0.0.1", () => {
          const port = (srv.address() as any).port;
          r({ url: `http://127.0.0.1:${port}`, close: () => new Promise((d) => srv.close(() => d())) });
        }));
    };
    const endpoints = await Promise.all([
      serve({ status: "ok" }),
      serve({ status: "ok", model: "one" }),
      serve(undefined), // answers /models and nothing else — /health 404s
    ]);
    try {
      const r = await statusReport(theme, undefined, endpoints.map((e, i) => ({
        server: { id: `local-${i}`, name: `Local ${i + 1}`, url: e.url },
        ready: true,
        mode: "single" as const,
        models: [],
      })));
      expect(rows(r).filter((l) => !l.includes("no model loaded"))).toEqual([
        "Local 1 \u00b7 llama.cpp",
        "Local 2 \u00b7 Strata",
        "Local 3", // an endpoint that never answered /health gets no stack named
      ]);
    } finally {
      for (const e of endpoints) await e.close();
    }
  });

  it("empty single-mode server → no model loaded", async () => {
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
      const r = await statusReport(theme, undefined, [
        {
          server: { id: "local-1", name: "Local", url: `http://127.0.0.1:${(server.address() as any).port}` },
          ready: true,
          mode: "single",
          models: [],
        },
      ]);
      expect(rows(r)).toEqual(["Local", "  \u25cb no model loaded"]);
      expect(r.models).toBe(0);
    } finally {
      await new Promise<void>((r) => server.close(() => r()));
    }
  });

  it("a sleeping model is counted in memory and raises the caveat", async () => {
    const sleeping: ServerInfo = {
      ...routerServer,
      models: [
        { id: "real-1", aliases: ["short"], status: { value: "sleeping", args: [] }, architecture: { input_modalities: ["text"] } },
      ],
    };
    const r = await statusReport(theme, undefined, [sleeping]);
    expect(r.sleeping).toBe(true);
    expect(r.loaded).toBe(1);
    // the endpoint that would report metrics is not called on a sleeping model
    expect(rows(r).some((l) => l.includes("KV Cache"))).toBe(false);
    const spec = statusSpec(theme, r);
    expect(spec.caveat).toContain("would wake them");
  });
});

describe("statusSpec (rendered)", () => {
  const server: ServerInfo = {
    server: { id: "local-1", name: "Local 1 (127.0.0.1:8080)", url: "http://127.0.0.1:1" },
    ready: true,
    mode: "router",
    models: [
      { id: "real-1", aliases: ["short"], status: { value: "loaded", args: ["--ctx-size", "1024"] }, architecture: { input_modalities: ["text"] } },
      { id: "other-1", status: { value: "unloaded", args: [] }, architecture: { input_modalities: ["text"] } },
    ],
  };

  const box = async (width: number, termRows = 0) =>
    renderOverlay(theme, statusSpec(theme, await statusReport(theme, { id: "short", provider: "local-1" } as any, [server])), width, termRows);

  it("keeps every line at the same visible width (box integrity)", async () => {
    expect(new Set((await box(80)).map((l) => visibleWidth(l))).size).toBe(1);
  });

  it("leads with what pi is running on, and names the state glyphs at the foot", async () => {
    const out = await box(80);
    const text = out.join("\n");
    expect(out[1]).toContain("llama-link status");
    expect(text).toContain("pi: short");
    expect(text).toContain("1 in memory \u00b7 2 listed");
    expect(text).toContain("Local 1 (127.0.0.1:8080)"); // the server is a section header
    expect(text).toContain("\u25cf loaded"); // key line decodes the glyphs
    expect(text).toContain("\u25cb unloaded");
    expect(text).toContain("Esc or q to close");
  });

  it("holds the box at the kit's minimum width", async () => {
    const out = await box(60);
    expect(new Set(out.map((l) => visibleWidth(l))).size).toBe(1);
    expect(out.join("\n")).toContain("Local 1 (127.0.0.1:8080)");
  });

  it("windows a tall report instead of losing its title in a short terminal", async () => {
    const out = await box(80, 12); // cap 10: the chrome alone leaves no room for all the rows
    expect(new Set(out.map((l) => visibleWidth(l))).size).toBe(1);
    expect(out.length).toBeLessThanOrEqual(Math.floor(12 * 0.9));
    expect(out[1]).toContain("llama-link status");
    expect(out.join("\n")).toMatch(/rows 1\u2013\d+ of \d+/);
  });

  it("paints the state glyph in its role, and the pi marker in accent", async () => {
    const r = await statusReport(mark, { id: "short", provider: "local-1" } as any, [server]);
    const text = r.blocks.flatMap((b) => [b.title, ...b.lines]).join("\n");
    expect(text).toContain("success:\u25cf"); // loaded
    expect(text).toContain("dim:(loaded)"); // the state word is secondary to the glyph
    expect(text).toContain("accent:\u2190");
    expect(text).toContain("dim:\u25cb"); // the catalog row's unloaded mark is quiet
  });
});

// ── /llama-version: one row per server, each server's own report ────────

describe("versionSpec", () => {
  const rows: BuildRow[] = [
    { name: "Local 1 (127.0.0.1:9931)", kind: "llama-cpp", build: "b11717-848bbda90" },
    { name: "Local 2 (127.0.0.1:8080)", kind: "strata", build: "Strata 0.1.49.2" },
    { name: "Local 3 (127.0.0.1:8090)", kind: "llama-cpp", build: null, why: "unreachable" },
  ];

  it("a dead slot reports no stack: nothing answered to be asked", () => {
    const out = renderOverlay(mark, versionSpec(mark, [{ name: "Local 3 (127.0.0.1:8090)", build: null, why: "unreachable" }]), 100, 0).join("\n");
    expect(out).toContain("error:not answering");
    // detectServer() falls back to llama-cpp when nothing answers; the status
    // title refuses that guess and so does this row.
    expect(out).not.toContain("llama.cpp");
  });

  it("the words: the build, or why there is none", () => {
    expect(formatBuild(rows[0])).toBe("b11717-848bbda90");
    expect(formatBuild(rows[2])).toBe("not answering");
    expect(formatBuild({ name: "x", kind: "llama-cpp", build: null, why: "no-build-info" })).toBe("answers, reports no build");
    expect(kindLabel("strata")).toBe("Strata");
    expect(kindLabel("llama-cpp")).toBe("llama.cpp");
  });

  it("one section per server: its stack and its own build", () => {
    const out = renderOverlay(mark, versionSpec(mark, rows), 100, 0).join("\n");
    expect(out).toContain("llama-link builds");
    expect(out).toContain("Local 1 (127.0.0.1:9931)");           // the slot and its endpoint
    expect(out).toContain("dim:llama.cpp \u00b7 text:b11717-848bbda90");   // the stack, then what it reports
    expect(out).toContain("dim:Strata \u00b7 text:Strata 0.1.49.2");
    expect(out).toContain("error:not answering");                // a missing build is not a silent blank
    expect(out).toContain("what each server reports about itself");
  });

  it("the headline answers per slot, without the endpoints", () => {
    const out = renderOverlay(theme, versionSpec(theme, [rows[0], rows[2]]), 100, 0);
    const headline = out[3];                       // border, title, blank, headline
    expect(headline).toContain("Local 1 b11717-848bbda90");
    expect(headline).toContain("Local 3 not answering");
    expect(headline).not.toMatch(/127\.0\.0\.1/);  // endpoints belong to the sections
    expect(out.join("\n")).toContain("Local 1 (127.0.0.1:9931)");
  });
});
