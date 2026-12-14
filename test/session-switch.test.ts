/**
 * index.ts model-switching glue: the session-start line (ONE notify naming
 * where pi's model lives, because pi keeps one status line for every
 * extension; session-start switches are the rescue when pi's own slot does
 * not answer, and the capacity switch when the server holds exactly one
 * model), and the /llama-load server choice (pinned to the current model's
 * provider only while that server answers).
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

type FakeEntry = { id: string; aliases?: string[]; status?: { value: string } };

/**
 * Minimal router-mode fake: /models listing + /models/load|unload.
 * `failFirst` answers 503 to that many requests — so a later probe sees a
 * different server state than an earlier one (the rescue's re-probe).
 */
async function fakeRouter(
  models: Record<string, string>,
  failFirst = 0,
  maxInstances?: number,
): Promise<string> {
  return fakeRouterRaw(
    Object.entries(models).map(([id, value]) => ({ id, status: { value } })),
    failFirst,
    maxInstances,
  );
}

/** The same fake over raw /models entries (aliases, states, unknown ids).
 *  `maxInstances` set makes /props answer it (router capacity); unset, /props
 *  404s and the capacity stays unknown. */
async function fakeRouterRaw(data: FakeEntry[], failFirst = 0, maxInstances?: number): Promise<string> {
  let seen = 0;
  const s = await new Promise<http.Server>((resolve) => {
    const srv = http.createServer((req, res) => {
      const send = (code: number, body: unknown) => {
        res.writeHead(code, { "Content-Type": "application/json" });
        res.end(JSON.stringify(body));
      };
      const url = (req.url || "").split("?")[0];
      if (seen++ < failFirst) return send(503, { error: { code: 503, message: "not running" } });
      if (url === "/models") return send(200, { data });
      if (url === "/props") {
        if (maxInstances === undefined) return send(404, { error: { code: 404, message: "not found" } });
        return send(200, { is_sleeping: false, role: "router", max_instances: maxInstances });
      }
      if (url === "/models/load" || url === "/models/unload") {
        let body = "";
        req.on("data", (c) => (body += c));
        req.on("end", () => {
          const { model } = JSON.parse(body || "{}");
          const hit = data.find((e) => e.id === model || e.aliases?.includes(model));
          if (hit) hit.status = { value: url === "/models/load" ? "loaded" : "unloaded" };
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

/**
 * One line, always. pi's showStatus rewrites the last status line rather than
 * appending (verified against the installed bundle), so the startup line is the
 * only thing pi leaves on screen — assert it is the LAST info notice.
 */
const lastInfo = (notices: string[]) =>
  [...notices].reverse().find((n) => n.startsWith("info:"));

describe("session-start line", () => {
  it("names where pi's model lives, address-free", async () => {
    const live = await fakeRouter({ m1: "loaded", m2: "unloaded" });
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.notices).toEqual([`info: m1 loaded on Local 1`]);
    expect(r.setModels).toEqual([]);
  });

  it("uses the state word the server gives — sleeping and loading included", async () => {
    const live = await fakeRouter({ m1: "sleeping", m2: "loading" });
    useSettings(live, null);
    expect((await run({ provider: "local-1", id: "m1" })).notices).toEqual([
      `info: m1 sleeping on Local 1`,
    ]);
    expect((await run({ provider: "local-1", id: "m2" })).notices).toEqual([
      `info: m2 loading on Local 1`,
    ]);
  });

  it("says `not loaded`, without a load hint, when nothing is resident", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "unloaded" });
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.notices).toEqual([`info: m1 not loaded on Local 1`]);
    expect(r.setModels).toEqual([]);
  });

  it("names the resident model when the capacity is unknown, and switches nothing", async () => {
    // No /props answer: capacity cannot be judged — announce, never switch.
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" });
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.notices).toEqual([`info: m1 not loaded on Local 1 — m2 loaded`]);
    expect(r.setModels).toEqual([]);
  });

  it("switches to the resident model when the server holds exactly one", async () => {
    // max_instances 1: pi's first request would evict m2 anyway — free switch.
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" }, 0, 1);
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual(["local-1/m2"]);
    expect(r.dialog).toBeUndefined();
    expect(lastInfo(r.notices)).toBe(
      `info: m1 not loaded on Local 1 — switched to m2`,
    );
  });

  it("sleeping counts as resident for the capacity switch", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "sleeping" }, 0, 1);
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual(["local-1/m2"]);
  });

  it("announces with the occupancy when the server has room (1 of 2)", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" }, 0, 2);
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual([]);
    expect(lastInfo(r.notices)).toBe(
      `info: m1 not loaded on Local 1 — m2 loaded (1/2)`,
    );
  });

  it("warns when the server is full — pi's model would evict a resident", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded", m3: "loaded" }, 0, 2);
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual([]);
    expect(r.notices).toContain(
      `warning: Local 1 is full — m2, m3 loaded (2/2); loading m1 evicts one`,
    );
  });

  it("headless at capacity one switches nothing", async () => {
    const live = await fakeRouter({ m1: "unloaded", m2: "loaded" }, 0, 1);
    useSettings(live, null);
    const r = await run({ provider: "local-1", id: "m1" }, undefined, undefined, false);
    expect(r.setModels).toEqual([]);
    expect(r.notices).toEqual([]);
  });

  it("never switches while every slot answers, even with pi's model unloaded", async () => {
    // Both servers up: pi's model choice is the user's, however little is resident.
    const own = await fakeRouter({ m1: "unloaded" });
    const remote = await fakeRouter({ m2: "loaded" });
    useSettings(own, remote);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual([]);
    expect(r.dialog).toBeUndefined();
    expect(lastInfo(r.notices)).toBe(`info: m1 not loaded on Local 1`);
  });

  it("switches only as a rescue: pi's own slot does not answer", async () => {
    const live = await fakeRouter({ m2: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual(["local-2/m2"]);
    expect(r.dialog).toBeUndefined();
    expect(lastInfo(r.notices)).toBe(
      `info: Local 1 not reachable — switched to m2 on Local 2`,
    );
  });

  it("keeps pi's model when another slot serves the same alias", async () => {
    const live = await fakeRouter({ m1: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual(["local-2/m1"]);
    expect(lastInfo(r.notices)).toBe(
      `info: Local 1 not reachable — switched to m1 on Local 2`,
    );
  });

  it("the rescue reports the switch once — not the switch and the rescue", async () => {
    const live = await fakeRouter({ m2: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual(["local-2/m2"]);
    expect(r.notices).toEqual([
      `info: Local 1 not reachable — switched to m2 on Local 2`,
    ]);
  });

  it("re-probes: a slot that came back is reported, not switched away from", async () => {
    // Dead for the session-start gather, back up for the rescue's re-probe.
    const flaky = await fakeRouter({ m1: "loaded" }, 1);
    const live = await fakeRouter({ m2: "loaded" });
    useSettings(flaky, live);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.setModels).toEqual([]);
    expect(lastInfo(r.notices)).toBe(`info: m1 loaded on Local 1`);
  });

  it("says only that nothing answers when no slot answers", async () => {
    useSettings(DEAD, "http://127.0.0.1:2");
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.notices).toEqual([`info: no local server reachable`]);
    expect(r.setModels).toEqual([]);
  });

  it("says nothing for a model this extension does not serve, and announces no dead slot", async () => {
    const live = await fakeRouter({ m2: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "anthropic", id: "claude" });
    expect(r.notices).toEqual([]);
    expect(r.setModels).toEqual([]);
    expect(r.dialog).toBeUndefined();
  });

  it("headless switches nothing and says nothing (notify is a no-op there)", async () => {
    const live = await fakeRouter({ m2: "loaded" });
    useSettings(DEAD, live);
    const r = await run({ provider: "local-1", id: "m1" }, undefined, undefined, false);
    expect(r.setModels).toEqual([]);
    expect(r.notices).toEqual([]);
  });

  it("reads pi's model by alias, not only by the server's own id", async () => {
    // Router listing whose model id is not the pi-visible alias.
    const s = await fakeRouterRaw([{ id: "/models/m1.gguf", aliases: ["m1"], status: { value: "loaded" } }]);
    useSettings(s, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.notices).toEqual([`info: m1 loaded on Local 1`]);
  });

  it("renders startup notice into the footer `llama` status slot when theme is present", async () => {
    const live = await fakeRouter({ m1: "loaded" });
    useSettings(live, null);
    const handlers: Record<string, any> = {};
    const statuses: Array<[string, string | undefined]> = [];
    const pi: any = {
      on: (name: string, h: any) => { handlers[name] = h; },
      registerCommand: () => {},
      registerProvider: () => {},
      unregisterProvider: () => {},
      getThinkingLevel: () => "low",
      setModel: async () => true,
    };
    mod.default(pi);
    const ctx: any = {
      model: { provider: "local-1", id: "m1" },
      hasUI: true,
      ui: {
        notify: () => { throw new Error("should not call notify when theme+setStatus exist"); },
        setStatus: (k: string, v: string | undefined) => { statuses.push([k, v]); },
        theme: { fg: (c: string, t: string) => `<${c}>${t}</${c}>` },
      },
      modelRegistry: { refresh: async () => {}, find: (provider: string, id: string) => ({ provider, id }) },
    };
    await handlers.session_start({}, ctx);
    expect(statuses).toContainEqual(["llama", "<dim>m1 loaded on Local 1</dim>"]);
    await handlers.session_shutdown({}, ctx);
    expect(statuses[statuses.length - 1]).toEqual(["llama", undefined]);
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

describe("settings edits land without /reload", () => {
  it("session_start re-reads settings-ext.json on its own", async () => {
    const dead = await fakeRouter({ m1: "loaded" });
    useSettings(dead, null);
    // Warm the settings cache the way any earlier command or session would have,
    // then edit the file behind it: the cache has to notice the file changed.
    server.resolveServers();
    const live = await fakeRouter({ m2: "loaded" });
    writeFileSync(join(agentDir, "settings-ext.json"), JSON.stringify({
      "llama-link": { serverUrl: live, secondaryUrl: null },
    }));
    const r = await run({ provider: "local-1", id: "m2" });
    expect(r.notices).toEqual([`info: m2 loaded on Local 1`]);
  });
});

/** A key-enforcing server: `/health` open (llama.cpp and Strata both run it that
 *  way), every authenticated endpoint a 401 — the state that reads as "offline"
 *  unless the refusal is kept apart from a non-answer. */
async function fakeKeyEnforced(): Promise<string> {
  const s = await new Promise<http.Server>((resolve) => {
    const srv = http.createServer((req, res) => {
      const url = (req.url || "").split("?")[0];
      if (url === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ status: "ok", api_key: true }));
        return;
      }
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: { type: "authentication_error", message: "missing or wrong API key" } }));
    });
    srv.listen(0, "127.0.0.1", () => resolve(srv));
  });
  servers.push(s);
  return `http://127.0.0.1:${(s.address() as any).port}`;
}

describe("a slot that answers but refuses the key", () => {
  it("warns at session_start and names the auth.json entry to create", async () => {
    const refused = await fakeKeyEnforced();
    useSettings(refused, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.notices).toEqual([
      `warning: llama-link: Local 1 (${portOf(refused)}) requires an API key — add one under "local-1" to auth.json`,
      `info: no local server reachable`,
    ]);
  });

  it("says `refuses the key stored for it` when a key exists but is rejected", async () => {
    const refused = await fakeKeyEnforced();
    useSettings(refused, null);
    writeFileSync(join(agentDir, "auth.json"), JSON.stringify({ "local-1": { type: "api_key", key: "wrong" } }));
    try {
      const r = await run({ provider: "local-1", id: "m1" });
      expect(r.notices).toContain(
        `warning: llama-link: Local 1 (${portOf(refused)}) refuses the key stored for it — replace it in auth.json`,
      );
    } finally {
      rmSync(join(agentDir, "auth.json"), { force: true });
    }
  });

  it("warns exactly once per session — the startup gather plus the rescue's re-probe", async () => {
    // startupLine's rescue probes every slot again: the reason must not repeat.
    const refused = await fakeKeyEnforced();
    useSettings(refused, null);
    const r = await run({ provider: "local-1", id: "m1" });
    expect(r.notices.filter((n) => n.startsWith("warning: llama-link:"))).toHaveLength(1);
  });

  it("/llama-load reports the refusal as a key problem, not an outage", async () => {
    const refused = await fakeKeyEnforced();
    const live = await fakeRouter({ m1: "unloaded" });
    useSettings(refused, live);
    const r = await run({ provider: "local-1", id: "m1" }, ["llama-load", "m1"]);
    expect(r.notices).toContain(
      `warning: Local 1 (${portOf(refused)}) refuses its API key (auth.json "local-1") — using Local 2 (${portOf(live)})`,
    );
    expect(r.setModels).toEqual(["local-2/m1"]);
  });
});
