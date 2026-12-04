/**
 * Strata backend support: kind detection via /health, and the
 * load/unload endpoint mapping (POST /load, POST /unload) against a
 * local HTTP server that emulates Strata's control-plane responses.
 *
 * HOME is redirected to a temp dir BEFORE importing the module
 * (server.ts' api-key resolution is HOME-bound).
 */
import { describe, it, expect, afterAll } from "vitest";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import http from "node:http";

const home = mkdtempSync(join(tmpdir(), "llama-link-strata-"));
process.env.HOME = home;
mkdirSync(join(home, ".pi", "agent"), { recursive: true });

import type { LoadProgressState } from "../server";

const server = await import("../server");

afterAll(() => {
  rmSync(home, { recursive: true, force: true });
});

// ── Fake servers ────────────────────────────────────────────────────────

interface Recorded { method?: string; url?: string; body?: string }

/**
 * Start a fake server. Every endpoint returns `json` (or `status` if set)
 * and records the last request; the `handlers` map overrides per path.
 * Unique server ids keep the kind cache from leaking across tests.
 */
const startFake = (
  id: string,
  handlers: Record<string, (req: Recorded, res: http.ServerResponse) => void>,
) =>
  new Promise<{ srv: http.Server; url: string; seen: Recorded[] }>((resolve) => {
    const seen: Recorded[] = [];
    const srv = http.createServer((req, res) => {
      let body = "";
      req.on("data", (c) => (body += c));
      req.on("end", () => {
        const rec: Recorded = { method: req.method, url: req.url, body };
        seen.push(rec);
        const path = (req.url ?? "").split("?")[0];
        const h = handlers[path];
        if (!h) {
          res.writeHead(404, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: { message: "not found" } }));
          return;
        }
        h(rec, res);
      });
    });
    srv.listen(0, "127.0.0.1", () => {
      resolve({ srv, url: `http://127.0.0.1:${(srv.address() as any).port}`, seen });
    });
  });

const closeServer = (srv: http.Server) =>
  new Promise<void>((r) => srv.close(() => r()));

const json = (res: http.ServerResponse, code: number, obj: unknown) => {
  res.writeHead(code, { "content-type": "application/json" });
  res.end(JSON.stringify(obj));
};

const cfg = (id: string, url: string) => ({ id, name: "Fake", url });

// ── detectServer ────────────────────────────────────────────────────────

describe("detectServer", () => {
  it("Strata /health (model field, no service name) → strata + configured model", async () => {
    const { srv, url } = await startFake("strata-health", {
      "/health": (_r, res) =>
        json(res, 200, { status: "ok", max_context: 65536, model: "qwen4exp", images: false, api_key: false, loaded: true }),
    });
    try {
      const info = await server.detectServer(cfg("strata-health", url));
      expect(info).toEqual({ kind: "strata", strataModel: "qwen4exp", reachable: true });
    } finally {
      await closeServer(srv);
    }
  });

  it("llama-server /health ({status:ok}) → llama-cpp", async () => {
    const { srv, url } = await startFake("llama-health", {
      "/health": (_r, res) => json(res, 200, { status: "ok" }),
    });
    try {
      const info = await server.detectServer(cfg("llama-health", url));
      expect(info).toEqual({ kind: "llama-cpp", reachable: true });
    } finally {
      await closeServer(srv);
    }
  });

  it("Strata /health names its own service — no model field needed", async () => {
    const { srv, url } = await startFake("strata-service", {
      "/health": (_r, res) => json(res, 200, { status: "ok", service: "strata", loaded: false }),
    });
    try {
      const info = await server.detectServer(cfg("strata-service", url));
      expect(info).toEqual({ kind: "strata", strataModel: undefined, reachable: true });
    } finally {
      await closeServer(srv);
    }
  });

  it("a service self-report outranks the model field — a server saying it is not Strata wins", async () => {
    // A router that reports the model it serves must not be read as Strata.
    const { srv, url } = await startFake("service-wins", {
      "/health": (_r, res) => json(res, 200, { status: "ok", service: "llama.cpp", model: "served-one" }),
    });
    try {
      expect(await server.detectServer(cfg("service-wins", url))).toEqual({ kind: "llama-cpp", reachable: true });
    } finally {
      await closeServer(srv);
    }
  });

  it("a /health that does not answer → reachable:false, and it is not cached", async () => {
    let up = false;
    const { srv, url } = await startFake("health-flap", {
      "/health": (_r, res) => (up ? json(res, 200, { status: "ok", model: "m1" }) : json(res, 503, { error: { message: "no engine" } })),
    });
    try {
      const c = cfg("health-flap", url);
      expect(await server.detectServer(c)).toEqual({ kind: "llama-cpp", reachable: false });
      // Asking again goes back to the network: a cached "nobody is home" would hide
      // a server started after the first probe.
      up = true;
      expect(await server.detectServer(c)).toEqual({ kind: "strata", strataModel: "m1", reachable: true });
    } finally {
      await closeServer(srv);
    }
  });

  it("caches the first answer per server", async () => {
    let calls = 0;
    const { srv, url } = await startFake("strata-cache", {
      "/health": (_r, res) => {
        calls++;
        json(res, 200, calls === 1 ? { status: "ok", model: "m1" } : { status: "ok" });
      },
    });
    try {
      const first = await server.detectServer(cfg("strata-cache", url));
      const second = await server.detectServer(cfg("strata-cache", url));
      expect(first.kind).toBe("strata");
      expect(second).toEqual(first);
      expect(calls).toBe(1);
    } finally {
      await closeServer(srv);
    }
  });
});

// ── loadModel / unloadModelOnServer endpoint mapping ────────────────────

describe("loadModel", () => {
  it("strata → POST /load (empty body), not /models/load", async () => {
    const { srv, url, seen } = await startFake("strata-load", {
      "/health": (_r, res) => json(res, 200, { status: "ok", model: "m1", loaded: false }),
      "/load": (_r, res) => json(res, 200, { status: "loaded" }),
    });
    try {
      await server.loadModel(cfg("strata-load", url), "m1");
      const post = seen.find((r) => r.method === "POST");
      expect(post?.url).toBe("/load");
      expect(post?.body).toBe("{}");
      expect(seen.some((r) => r.url === "/models/load")).toBe(false);
    } finally {
      await closeServer(srv);
    }
  });

  it("llama-cpp → POST /models/load with the model id", async () => {
    const { srv, url, seen } = await startFake("llama-load", {
      "/health": (_r, res) => json(res, 200, { status: "ok" }),
      "/models/load": (_r, res) => json(res, 200, {}),
    });
    try {
      await server.loadModel(cfg("llama-load", url), "m2");
      const post = seen.find((r) => r.method === "POST");
      expect(post?.url).toBe("/models/load");
      expect(JSON.parse(post?.body || "")).toEqual({ model: "m2" });
    } finally {
      await closeServer(srv);
    }
  });

  it("strata GPU busy (503) → error carries Strata's message", async () => {
    const { srv, url } = await startFake("strata-busy", {
      "/health": (_r, res) => json(res, 200, { status: "ok", model: "m1", loaded: false }),
      "/load": (_r, res) =>
        json(res, 503, { error: { type: "server_error", message: "the GPU is in use by another program" } }),
    });
    try {
      await expect(server.loadModel(cfg("strata-busy", url), "m1")).rejects.toThrow(
        "the GPU is in use by another program",
      );
    } finally {
      await closeServer(srv);
    }
  });
});

describe("unloadModelOnServer", () => {
  it("strata → POST /unload, not /models/unload", async () => {
    const { srv, url, seen } = await startFake("strata-unload", {
      "/health": (_r, res) => json(res, 200, { status: "ok", model: "m1", loaded: true }),
      "/unload": (_r, res) => json(res, 200, { status: "unloaded" }),
    });
    try {
      await server.unloadModelOnServer(cfg("strata-unload", url), "m1");
      const post = seen.find((r) => r.method === "POST");
      expect(post?.url).toBe("/unload");
      expect(seen.some((r) => r.url === "/models/unload")).toBe(false);
    } finally {
      await closeServer(srv);
    }
  });

  it("strata busy (409) → HTTP 409 error", async () => {
    const { srv, url } = await startFake("strata-unload-busy", {
      "/health": (_r, res) => json(res, 200, { status: "ok", model: "m1", loaded: true }),
      "/unload": (_r, res) => json(res, 409, { status: "busy" }),
    });
    try {
      await expect(server.unloadModelOnServer(cfg("strata-unload-busy", url), "m1")).rejects.toThrow(
        /HTTP 409/,
      );
    } finally {
      await closeServer(srv);
    }
  });

  it("llama-cpp → POST /models/unload with the model id", async () => {
    const { srv, url, seen } = await startFake("llama-unload", {
      "/health": (_r, res) => json(res, 200, { status: "ok" }),
      "/models/unload": (_r, res) => json(res, 200, {}),
    });
    try {
      await server.unloadModelOnServer(cfg("llama-unload", url), "m2");
      const post = seen.find((r) => r.method === "POST");
      expect(post?.url).toBe("/models/unload");
      expect(JSON.parse(post?.body || "")).toEqual({ model: "m2" });
    } finally {
      await closeServer(srv);
    }
  });
});

// ── loadModelAndWait against a fake Strata ─────────────────────────────

describe("loadModelAndWait (strata)", () => {
  it("reports loading before the blocking /load, then settles on /models", async () => {
    let loadDone = false;
    const unloaded = { data: [{ id: "m1", status: { value: "unloaded" } }] };
    const loaded = { data: [{ id: "m1", status: { value: "loaded" } }] };
    const { srv, url } = await startFake("strata-wait", {
      "/health": (_r, res) => json(res, 200, { status: "ok", model: "m1", loaded: false }),
      "/load": (_r, res) => {
        // block briefly like a real cold start, then answer
        setTimeout(() => { loadDone = true; json(res, 200, { status: "loaded" }); }, 60);
      },
      "/models": (_r, res) => json(res, 200, loadDone ? loaded : unloaded),
    });
    try {
      const statuses: Array<LoadProgressState | undefined> = [];
      let statusBeforeLoad = false;
      await server.loadModelAndWait(cfg("strata-wait", url), "m1", (s) => {
        statuses.push(s);
        // raw state, never a pre-styled string — the caller owns the display
        if (s?.status === "loading" && !loadDone) statusBeforeLoad = true;
      });
      expect(statusBeforeLoad).toBe(true); // status set while /load is still blocking
      expect(statuses[statuses.length - 1]).toBeUndefined(); // cleared on finish
    } finally {
      await closeServer(srv);
    }
  });

  it("keeps polling while /models lists nothing (engine starting, data:[])", async () => {
    let tick = 0;
    const { srv, url } = await startFake("strata-wait-empty", {
      "/health": (_r, res) => json(res, 200, { status: "ok", model: "m1", loaded: false }),
      "/load": (_r, res) => setTimeout(() => json(res, 200, { status: "loaded" }), 50),
      "/models": (_r, res) => json(res, 200, ++tick < 4 ? { data: [] } : { data: [{ id: "m1", status: { value: "loaded" } }] }),
    });
    try {
      await server.loadModelAndWait(cfg("strata-wait-empty", url), "m1");
      expect(tick).toBeGreaterThanOrEqual(4); // survived the empty-listing window
    } finally {
      await closeServer(srv);
    }
  });

  it("gives up on a load that never reports loaded", async () => {
    // /load answers, /models never lists the model as loaded: without a
    // deadline the command would hang for the rest of the session.
    const { srv, url } = await startFake("strata-stuck", {
      "/health": (_r, res) => json(res, 200, { status: "ok", model: "m1", loaded: false }),
      "/load": (_r, res) => json(res, 200, { status: "loaded" }),
      "/models": (_r, res) => json(res, 200, { data: [{ id: "m1", status: { value: "unloaded" } }] }),
    });
    try {
      await expect(server.loadModelAndWait(cfg("strata-stuck", url), "m1", undefined, 300)).rejects.toThrow(
        /Timed out waiting for m1 to load/,
      );
    } finally {
      await closeServer(srv);
    }
  });
});

// ── Catalog reuse (the /models fetches a load command would make twice) ──

describe("loadModelAndWait (catalog reuse)", () => {
  it("answers with the /models response that proved the load", async () => {
    let loadDone = false;
    const { srv, url } = await startFake("wait-answer", {
      "/health": (_r, res) => json(res, 200, { status: "ok" }),
      "/models/load": (_r, res) => json(res, 200, (loadDone = true)),
      "/models": (_r, res) =>
        json(res, 200, { data: [{ id: "m1", status: { value: loadDone ? "loaded" : "unloaded" } }] }),
    });
    try {
      const res = await server.loadModelAndWait(cfg("wait-answer", url), "m1");
      // The switch to this model reads its entry out of this very answer, so
      // it has to be the loaded one — not a snapshot from before /load.
      expect(res.data.map((m) => [m.id, m.status?.value])).toEqual([["m1", "loaded"]]);
    } finally {
      await closeServer(srv);
    }
  });

  it("resolves an alias from the caller's catalog instead of re-fetching", async () => {
    let loadDone = false;
    const { srv, url, seen } = await startFake("wait-preload", {
      "/health": (_r, res) => json(res, 200, { status: "ok" }),
      "/models/load": (_r, res) => json(res, 200, (loadDone = true)),
      "/models": (_r, res) =>
        json(res, 200, { data: [{ id: "real-id", aliases: ["short"], status: { value: loadDone ? "loaded" : "unloaded" } }] }),
    });
    try {
      const res = await server.loadModelAndWait(cfg("wait-preload", url), "short", undefined, undefined, {
        data: [{ id: "real-id", aliases: ["short"], status: { value: "unloaded" } }],
      });
      const posts = seen.filter((r) => r.method === "POST");
      expect(JSON.parse(posts[0]?.body || "")).toEqual({ model: "real-id" }); // alias resolved from the given catalog
      // The given catalog answered the alias question, so exactly one
      // /models GET happens: the poll that watched the load land. Without
      // preloaded there would be two (lookup, then poll).
      const polls = seen.filter((r) => r.url === "/models" && r.method !== "POST");
      expect(polls.length).toBe(1);
      expect(res.data[0]?.status?.value).toBe("loaded");
    } finally {
      await closeServer(srv);
    }
  });
});

// ── VRAM sharing (GET /v1/status, POST /v1/vram) ───────────────────────

const vramFigures = {
  reserve_mib: 6144,
  expert_slots: 3397,
  expert_slots_full: 8042,
  expert_cache_mib: 6656,
  expert_cache_full_mib: 15614,
  vram_free_mib: 7727,
  prompt_chunk: 8192,
  elastic: true,
};

describe("fetchVram", () => {
  it("the vram block of /v1/status", async () => {
    const { srv, url } = await startFake("strata-vram-status", {
      "/v1/status": (_r, res) => json(res, 200, { loaded: true, vram: vramFigures }),
    });
    try {
      expect(await server.fetchVram(cfg("strata-vram-status", url))).toEqual(vramFigures);
    } finally {
      await closeServer(srv);
    }
  });

  it("the card's total rides along for the menu's fractions", async () => {
    const { srv, url } = await startFake("strata-vram-total", {
      "/v1/status": (_r, res) => json(res, 200, { loaded: true, vram: vramFigures, machine: { gpu: { total_mib: 24564 } } }),
    });
    try {
      expect(await server.readVram(cfg("strata-vram-total", url))).toEqual({ figures: vramFigures, totalMib: 24564 });
    } finally {
      await closeServer(srv);
    }
  });

  it("the llama.cpp fork reports the card total in gpus[].vram_total_bytes", async () => {
    const { srv, url } = await startFake("fork-vram-total", {
      "/v1/status": (_r, res) =>
        json(res, 200, {
          vram: vramFigures,
          gpus: [{ index: 0, name: "NVIDIA GeForce RTX 4090", vram_total_bytes: 24564 * 1_048_576 }],
        }),
    });
    try {
      expect(await server.readVram(cfg("fork-vram-total", url))).toEqual({ figures: vramFigures, totalMib: 24564 });
    } finally {
      await closeServer(srv);
    }
  });

  it("no vram block (engine down, or no such route) → null", async () => {
    const { srv, url } = await startFake("strata-vram-absent", {
      "/v1/status": (_r, res) => json(res, 200, { loaded: false, vram: { elastic: true } }),
    });
    try {
      expect(await server.fetchVram(cfg("strata-vram-absent", url))).toBeNull();
      expect(await server.fetchVram(cfg("strata-vram-dead", "http://127.0.0.1:1"))).toBeNull();
    } finally {
      await closeServer(srv);
    }
  });
});

describe("setVramReserve", () => {
  it("POST /v1/vram with the MiB asked for, and the engine's new figures back", async () => {
    const { srv, url, seen } = await startFake("strata-vram-set", {
      "/v1/vram": (r, res) => json(res, 200, { status: "ok", ...vramFigures }),
    });
    try {
      const out = await server.setVramReserve(cfg("strata-vram-set-a", url), 6144);
      expect(out.status).toBe("ok");
      expect(out.expert_slots).toBe(3397);
      expect(JSON.parse(seen[0].body!)).toEqual({ reserve_mib: 6144 });
      expect(seen[0].method).toBe("POST");
    } finally {
      await closeServer(srv);
    }
  });

  it("null rides to the engine (its own default comes back), 0 says so", async () => {
    const { srv, url, seen } = await startFake("strata-vram-null", {
      "/v1/vram": (r, res) =>
        json(res, 200, { status: "not loaded", reserve_mib: JSON.parse(r.body!).reserve_mib, note: "applied when the model loads" }),
    });
    try {
      const back = await server.setVramReserve(cfg("strata-vram-null-a", url), null);
      expect(JSON.parse(seen[0].body!)).toEqual({ reserve_mib: null });
      expect(back.note).toBe("applied when the model loads");
      await server.setVramReserve(cfg("strata-vram-null-a", url), 0);
      expect(JSON.parse(seen[1].body!)).toEqual({ reserve_mib: 0 });
    } finally {
      await closeServer(srv);
    }
  });

  it("an engine that cannot resize says so", async () => {
    const { srv, url } = await startFake("strata-vram-veto", {
      "/v1/vram": (_r, res) => json(res, 400, { error: { message: "this engine cannot resize its VRAM use (--vram-elastic)" } }),
    });
    try {
      await expect(server.setVramReserve(cfg("strata-vram-veto-a", url), 3000))
        .rejects.toThrow("--vram-elastic");
    } finally {
      await closeServer(srv);
    }
  });
});

describe("vramChoices", () => {
  const total = 24564;
  it("card-relative toggles, the engine's own reserve, and a custom row", () => {
    const rows = server.vramChoices({ reserve_mib: 0, expert_slots: 8042 }, total);
    expect(rows.map((r) => r.kind)).toEqual(["set", "set", "set", "set", "set", "custom"]);
    expect(rows[0].label).toBe("no buffer — the whole card for inference ●");   // what it does now
    expect(rows.slice(1, 4).map((r) => (r as { mib: number }).mib)).toEqual([6141, 12282, 18423]);
    expect(rows[1].label).toContain("6141 MiB buffer");
    expect(rows[1].label).not.toContain("●");
    expect(rows[4]).toEqual({ kind: "set", mib: null, label: `back to what the engine started with (its "--vram-reserve-mib")` });
  });
  it("no card total reported → no fractions, and nothing is marked", () => {
    const rows = server.vramChoices(null, null);
    expect(rows.map((r) => r.kind)).toEqual(["set", "set", "custom"]);
    expect(rows.every((r) => !r.label.includes("●"))).toBe(true);   // nothing known, nothing marked
  });
});

describe("parseVramArg", () => {
  it("bare shows, off/0 clears the buffer, default asks the config, a number sets it", () => {
    expect(server.parseVramArg("")).toEqual({ show: true });
    expect(server.parseVramArg("off")).toEqual({ mib: 0 });
    expect(server.parseVramArg("0")).toEqual({ mib: 0 });
    expect(server.parseVramArg("default")).toEqual({ mib: null });
    expect(server.parseVramArg("6144")).toEqual({ mib: 6144 });
    expect(server.parseVramArg(" 6_144 ")).toEqual({ mib: 6144 });
  });
  it("nothing else counts", () => {
    for (const bad of ["6 GiB", "-1", "1.5", "all", "off 2048"]) expect(server.parseVramArg(bad)).toBeNull();
  });
});

describe("formatVram", () => {
  it("the buffer, how much of the expert arena is mapped, what the card has left", () => {
    expect(server.formatVram(vramFigures)).toBe(
      "6144 MiB buffer · expert cache 3397/8042 slots, 6.5/15.2 GiB · 7727 MiB free on the card",
    );
    expect(server.formatVram({ ...vramFigures, reserve_mib: 0 })).toContain("no buffer");
    // mapped == allocated is the untouched arena: it prints once, because a pair of equal numbers reads as a bug
    const whole = { ...vramFigures, reserve_mib: 0, expert_slots: 8042, expert_slots_full: 8042 };
    expect(server.formatVram({ ...whole, expert_cache_mib: 15614, expert_cache_full_mib: 15614 })).toBe(
      "no buffer · expert cache 8042 slots, 15.2 GiB · 7727 MiB free on the card",
    );
    // the engine's per-segment rounding can put the mapped figure a couple MiB over the arena — never print that
    expect(server.formatVram({ ...whole, expert_cache_mib: 15616, expert_cache_full_mib: 15614 })).toBe(
      "no buffer · expert cache 8042 slots, 15.2 GiB · 7727 MiB free on the card",
    );
  });
  it("figures an unloaded engine leaves out, plus its note", () => {
    expect(server.formatVram({ reserve_mib: 6144, status: "not loaded", note: "applied when the model loads" })).toBe(
      "6144 MiB buffer · applied when the model loads",
    );
    expect(server.formatVram({ reserve_mib: null })).toBe("buffer: the engine's own");
  });
});

// ── What each server says it is built from (GET /props, GET /v1/status) ───

describe("fetchBuild", () => {
  it("llama.cpp /props build_info, asked with autoload=false so no model wakes", async () => {
    const { srv, url, seen } = await startFake("build-llama", {
      "/health": (_r, res) => json(res, 200, { status: "ok" }),
      "/props": (_r, res) => json(res, 200, { role: "router", build_info: "b11717-848bbda90" }),
    });
    try {
      expect(await server.fetchBuild(cfg("build-llama", url))).toEqual({ build: "b11717-848bbda90" });
      expect(seen.map((r) => r.url)).toContain("/props?autoload=false");
    } finally {
      await closeServer(srv);
    }
  });

  it("Strata engine unloaded: /props 503s, /v1/status carries the engine version", async () => {
    const { srv, url } = await startFake("build-strata-down", {
      "/health": (_r, res) => json(res, 200, { status: "ok", model: "qwen4exp", loaded: false }),
      "/props": (_r, res) => json(res, 503, { error: { code: 503, message: "engine is not running" } }),
      "/v1/status": (_r, res) => json(res, 200, { service: "strata", loaded: false, engine: "0.1.49.2" }),
    });
    try {
      expect(await server.fetchBuild(cfg("build-strata-down", url))).toEqual({ build: "0.1.49.2" });
    } finally {
      await closeServer(srv);
    }
  });

  it("answers, but names no build (a llama.cpp old enough not to report one)", async () => {
    const { srv, url } = await startFake("build-silent", {
      "/health": (_r, res) => json(res, 200, { status: "ok" }),
      "/props": (_r, res) => json(res, 200, { is_sleeping: false }),
    });
    try {
      expect(await server.fetchBuild(cfg("build-silent", url))).toEqual({ build: null, why: "no-build-info" });
    } finally {
      await closeServer(srv);
    }
  });

  it("nothing listening → unreachable, not an invented build", async () => {
    expect(await server.fetchBuild(cfg("build-dead", "http://127.0.0.1:1"))).toEqual({ build: null, why: "unreachable" });
  });
});

// ── Which server /llama-vram may move (pure: no network) ───────────────

const llama = { id: "local-1", name: "Local 1 (127.0.0.1:9931)", url: "http://127.0.0.1:9931" };
const strata = { id: "local-2", name: "Local 2 (127.0.0.1:8080)", url: "http://127.0.0.1:8080" };
const strata2 = { id: "local-3", name: "Local 3 (127.0.0.1:8090)", url: "http://127.0.0.1:8090" };
// The knob is a capability, not an identity: true where /v1/status gave VRAM figures
// (Strata, or a llama.cpp build with the elastic-VRAM endpoints), false where it gave none.
const NO_KNOB = false;
const KNOB = true;

describe("pickVramTarget", () => {
  it("pi runs on the server with the knob → that server, and only it", () => {
    expect(server.pickVramTarget([llama, strata], [NO_KNOB, KNOB], "local-2")).toEqual({ target: strata });
  });

  it("pi runs on a server without the knob → refuse: the knob is not there to reach past to another", () => {
    expect(server.pickVramTarget([llama, strata], [NO_KNOB, KNOB], "local-1")).toEqual({
      why: "current-server-unsupported", current: llama, capable: [strata],
    });
  });

  it("no knob anywhere → the same refusal, with no alternative to name", () => {
    expect(server.pickVramTarget([llama], [NO_KNOB], "local-1")).toEqual({
      why: "current-server-unsupported", current: llama, capable: [],
    });
  });

  it("pi runs on no configured server (a cloud model): a lone knobbed server stands in", () => {
    expect(server.pickVramTarget([llama, strata], [NO_KNOB, KNOB], "anthropic")).toEqual({ target: strata });
    expect(server.pickVramTarget([llama, strata], [NO_KNOB, KNOB], undefined)).toEqual({ target: strata });
  });

  it("several knobbed servers and pi runs on neither → ask, never guess", () => {
    expect(server.pickVramTarget([strata, strata2], [KNOB, KNOB], "anthropic")).toEqual({
      why: "ambiguous", capable: [strata, strata2],
    });
  });

  it("nothing configured → none, saying how many servers there are", () => {
    expect(server.pickVramTarget([], [], "anthropic")).toEqual({ why: "none", servers: 0 });
  });
});
