/**
 * index.ts model-switching glue: the session-start auto-switch (the current
 * model is unusable when its own server doesn't answer or it isn't loaded
 * there, and any loaded model on a reachable server is then a candidate,
 * cross-server — picked deterministically, no dialog) and the /llama-load
 * server choice (pinned to the current model's provider only while that
 * server answers).
 *
 * HOME is redirected to a temp dir BEFORE importing index.ts (settings,
 * models.json and the metadata store are HOME-bound).
 */
import { describe, it, expect, afterAll } from "vitest";
import { mkdirSync, mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import http from "node:http";

const home = mkdtempSync(join(tmpdir(), "llama-link-switch-"));
process.env.HOME = home;
const agentDir = join(home, ".pi", "agent");
mkdirSync(agentDir, { recursive: true });

const mod: any = await import("../index");
const server = await import("../server");

/** Minimal router-mode fake: /models listing + /models/load|unload. */
async function fakeRouter(models: Record<string, string>): Promise<string> {
  const s = await new Promise<http.Server>((resolve) => {
    const srv = http.createServer((req, res) => {
      const send = (code: number, body: unknown) => {
        res.writeHead(code, { "Content-Type": "application/json" });
        res.end(JSON.stringify(body));
      };
      const url = (req.url || "").split("?")[0];
      if (url === "/models") {
        return send(200, { data: Object.entries(models).map(([id, value]) => ({ id, status: { value } })) });
      }
      if (url === "/models/load" || url === "/models/unload") {
        let body = "";
        req.on("data", (c) => (body += c));
        req.on("end", () => {
          const { model } = JSON.parse(body || "{}");
          models[model] = url === "/models/load" ? "loaded" : "unloaded";
          send(200, { success: true });
        });
        return;
      }
      send(404, { error: { code: 404, message: "not found" } });
    });
    srv.listen(0, "127.0.0.1", () => resolve(srv));
  });
  servers.push(s);
  return `http://127.0.0.1:${(s.address() as any).port}`;
}
const servers: http.Server[] = [];
afterAll(() => {
  servers.forEach((s) => s.close());
  rmSync(home, { recursive: true, force: true });
});

const DEAD = "http://127.0.0.1:1"; // connection refused

function useSettings(serverUrl: string, secondaryUrl: string | null): void {
  writeFileSync(join(agentDir, "settings-ext.json"), JSON.stringify({
    "llama-link": { serverUrl, secondaryUrl },
  }));
  server.resetSettingsCache();
}

interface Run { notices: string[]; dialog?: { question: string; options: string[] }; setModels: string[] }

/** Drives one session_start (or one /llama-load) through the real handler. */
async function run(
  model: { provider: string; id: string },
  cmd?: [string, string],
  pick?: (options: string[]) => string | undefined,
  hasUI = true,
): Promise<Run> {
  const handlers: Record<string, any> = {};
  const commands: Record<string, any> = {};
  const setModels: string[] = [];
  const pi: any = {
    on: (name: string, h: any) => { handlers[name] = h; },
    registerCommand: (name: string, def: any) => { commands[name] = def.handler; },
    registerProvider: () => {},
    unregisterProvider: () => {},
    getThinkingLevel: () => "low",
    setModel: async (m: any) => { setModels.push(`${m.provider}/${m.id}`); return true; },
  };
  mod.default(pi);

  const notices: string[] = [];
  let dialog: Run["dialog"];
  const ctx: any = {
    model,
    hasUI,
    ui: {
      // Mirrors pi's noOpUIContext: a headless run has no notify to hear.
      notify: hasUI ? (m: string, t?: string) => { notices.push(`${t ?? "info"}: ${m}`); } : () => {},
      select: hasUI
        ? async (q: string, opts: string[]) => {
            dialog = { question: q, options: opts };
            return pick ? pick(opts) : opts[0];
          }
        : async () => undefined,
      setStatus: () => {},
      theme: undefined,
    },
    modelRegistry: {
      refresh: async () => {},
      find: (provider: string, id: string) => ({ provider, id }),
    },
  };

  if (cmd) await commands[cmd[0]](cmd[1], ctx);
  else await handlers.session_start({}, ctx);
  await handlers.session_shutdown?.({}, ctx);
  return { notices, dialog, setModels };
}

const portOf = (url: string) => url.replace(/^https?:\/\//, "");

describe("session-start switch", () => {
  it("switches to a loaded model on another server when the current one is unreachable", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "local-1", id: "m1" });

    expect(r.notices).toContain(`info: llama-link: Local 1 (${portOf(DEAD)}) not available`);
    expect(r.notices).toContain(
      `info: llama-link: switched to m2 on Local 2 (${portOf(live)}) — current model m1 is on Local 1 (${portOf(DEAD)}), which is not available`,
    );
    expect(r.setModels).toEqual(["local-2/m2"]);
  });

  it("never asks — the switch is a notification, not a dialog", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.dialog).toBeUndefined();
  });

  it("prefers a loaded model on the current model's own server over a remote one", async () => {
    // Switching inside one server changes less than switching servers.
    const own = await fakeRouter({ m1: "unloaded", m2: "loaded" });
    const remote = await fakeRouter({ m3: "loaded" });
    useSettings(own, remote);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual(["local-1/m2"]);
    expect(r.notices).toContain(
      `info: llama-link: switched to m2 on Local 1 (${portOf(own)}) — current model m1 is not loaded on Local 1 (${portOf(own)})`,
    );
  });

  it("switches same-server when the current model simply isn't loaded", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" });
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual(["local-1/m2"]);
    expect(r.notices.some((n) => /unreachable/.test(n))).toBe(false);
  });

  it("headless switches nothing and says nothing (notify is a no-op there)", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "local-1", id: "m1" }, undefined, undefined, false);
    expect(r.setModels).toEqual([]);
    expect(r.notices).toEqual([]);
  });

  it("switches nothing when the current model is loaded where it belongs", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" });
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m2" });
    expect(r.dialog).toBeUndefined();
    expect(r.setModels).toEqual([]);
    expect(r.notices).toContain(`info: llama-link: m2 loaded on Local 1 (${portOf(live)}) — current model`);
  });

  it("waits instead of switching while the current model is still loading", async () => {
    const live = await fakeRouter({ m1: "loading", m2: "loaded" });
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.dialog).toBeUndefined();
    expect(r.setModels).toEqual([]);
  });

  it("announces loaded models and the dead slot but never switches for a non-llama current model", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "anthropic", id: "claude" });
    expect(r.dialog).toBeUndefined();
    expect(r.setModels).toEqual([]);
    expect(r.notices).toContain(`info: llama-link: m2 loaded on Local 2 (${portOf(live)})`);
    // A slot that does not answer is announced whoever the current model is —
    // plainly, because its models stay registered from the last known catalog.
    expect(r.notices).toContain(`info: llama-link: Local 1 (${portOf(DEAD)}) not available`);
    expect(r.notices.some((n) => /^(warning|error):/.test(n))).toBe(false);
  });
});

describe("/llama-load server choice", () => {
  it("falls back to the reachable server when the pinned one is down", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "local-1", id: "m1" }, ["llama-load", "m1"]);
    expect(r.notices).toContain(`warning: Local 1 (${portOf(DEAD)}) unreachable — using Local 2 (${portOf(live)})`);
    expect(r.notices).toContain(`info: Loaded m1 on Local 2 (${portOf(live)})`);
    expect(r.setModels).toEqual(["local-2/m1"]);
  });

  it("loads an explicit id on the server that actually has it", async () => {
    const a = await fakeRouter({ a1: "unloaded" });
    const b = await fakeRouter({ b1: "unloaded" });
    useSettings(a, b);
    const r = await run({ provider: "local-1", id: "a1" }, ["llama-load", "b1"]);
    expect(r.notices).toContain(`info: b1 is on Local 2 (${portOf(b)}), not Local 1 (${portOf(a)}) — loading there`);
    expect(r.setModels).toEqual(["local-2/b1"]);
  });

  it("asks which server when the pinned provider is absent and both answer", async () => {
    const a = await fakeRouter({ a1: "unloaded" });
    const b = await fakeRouter({ b1: "unloaded" });
    useSettings(a, b);
    // "local-3" is a stale provider id that no configured server owns
    const r = await run({ provider: "local-3", id: "a1" }, ["llama-load", "a1"]);
    expect(r.dialog?.question).toBe("Load model on which server:");
    expect(r.dialog?.options).toEqual([`Local 1 (${portOf(a)})`, `Local 2 (${portOf(b)})`]);
    expect(r.setModels).toEqual(["local-1/a1"]);
  });

  it("errors when no configured server answers", async () => {
    useSettings(DEAD, "http://127.0.0.1:2");
    const r = await run({ provider: "local-1", id: "m1" }, ["llama-load", "m1"]);
    expect(r.notices).toContain(`error: Local 1 (${portOf(DEAD)}) unreachable`);
    expect(r.setModels).toEqual([]);
  });
});

describe("provider registration per extension instance", () => {
  // pi creates a fresh ModelRuntime — and re-runs the extension factory out of
  // the cached module — at every session replacement (/nn, /resume, fork,
  // /reload). Registrations live on the runtime, so an instance that does not
  // register leaves that runtime with no llama provider: the session's model
  // then resolves against whatever pi has on disk instead.
  function instance() {
    const registered: string[] = [];
    const handlers: Record<string, any> = {};
    const pi: any = {
      on: (name: string, h: any) => { handlers[name] = h; },
      registerCommand: () => {},
      registerProvider: (provider: any) => registered.push(provider.id),
      unregisterProvider: () => {},
    };
    mod.default(pi);
    return { pi, handlers, registered };
  }

  /** session_start with a headless-ish ctx (only what reconcile touches). */
  async function startSession(inst: ReturnType<typeof instance>): Promise<void> {
    await inst.handlers.session_start({}, {
      model: { provider: "anthropic", id: "claude" },
      hasUI: false,
      ui: { notify: () => {}, select: async () => undefined, setStatus: () => {}, theme: undefined },
      modelRegistry: { refresh: async () => {}, find: () => undefined, getAll: () => [] },
    });
  }

  it("registers every configured server on each new instance", async () => {
    const a = await fakeRouter({ a1: "loaded" });
    const b = await fakeRouter({ b1: "loaded" });
    useSettings(a, b);

    const first = instance();
    const second = instance();
    expect(first.registered).toEqual(["local-1", "local-2"]);
    expect(second.registered).toEqual(["local-1", "local-2"]);
  });

  it("still dedupes within one instance (session_start re-reconciles)", async () => {
    const a = await fakeRouter({ a1: "loaded" });
    const b = await fakeRouter({ b1: "loaded" });
    useSettings(a, b);

    const inst = instance();
    await startSession(inst);
    expect(inst.registered).toEqual(["local-1", "local-2"]);
  });
});
