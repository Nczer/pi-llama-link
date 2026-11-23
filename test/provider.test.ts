/**
 * provider.ts: the pure model builder (alias ids, context-size fallback
 * chain, HF-cache filtering, capability overlay, tuning bake) and the
 * native provider's refreshModels (local HTTP /models, fake publish,
 * restored-store tuning re-bake).
 *
 * HOME is redirected to a temp dir BEFORE importing the module: the
 * metadata path binds at module load, and refreshModels reads (and on
 * alias re-keying writes) the real metadata file.
 */
import { describe, it, expect, afterAll, beforeAll } from "vitest";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import http from "node:http";

const home = mkdtempSync(join(tmpdir(), "llama-link-provider-"));
process.env.HOME = home;
mkdirSync(join(home, ".pi", "agent"), { recursive: true });

import type { ModelsDataProperty } from "../server";
import type { ModelMetadata } from "../metadata";

const provider = await import("../provider");
const serverMod = await import("../server");

/** pi types a provider's catalog methods as optional (a provider need not
 *  implement them); llama-link always builds them, so the narrowing lives here
 *  once instead of as an assertion at every call site. */
type BuiltProvider = ReturnType<typeof provider.createLlamaLinkProvider>;
const buildProvider = (server: Parameters<typeof provider.createLlamaLinkProvider>[0]) =>
  provider.createLlamaLinkProvider(server) as BuiltProvider &
    Required<Pick<BuiltProvider, "getModels" | "refreshModels">>;

afterAll(() => {
  delete process.env.LLAMA_SERVER_URL;
  rmSync(home, { recursive: true, force: true });
});

// ── Fixtures ────────────────────────────────────────────────────────────

const SERVER = "local-1";

const MODELS: ModelsDataProperty[] = [
  {
    id: "real-qwen",
    aliases: ["qwen"],
    architecture: { input_modalities: ["text", "image"] },
    meta: { n_ctx: 8192 },
  },
  {
    id: "real-gemma",
    aliases: ["gemma"],
    architecture: { input_modalities: ["text", "audio"] },
    meta: { n_ctx_train: 4096 },
  },
  { id: "real-plain" }, // no alias, no meta, no architecture
];

const OVERLAY: ModelMetadata = {
  [SERVER]: {
    qwen: { thinking: "effort", effortLevels: ["high", "medium"], effortAliases: { max: "high" } },
    gemma: { thinking: "toggle", contextWindow: 65536 },
  },
};

const PREVIOUS: Array<Record<string, any>> = [
  { id: "real-plain", contextWindow: 32768, maxTokens: 32768 },
  { id: "qwen" },
];

function build(
  models: ModelsDataProperty[] = MODELS,
  overlay: ModelMetadata = OVERLAY,
  previous: Array<Record<string, any>> = PREVIOUS,
) {
  return provider.buildModels(
    SERVER,
    provider.filterExposed(models),
    provider.resolveApiIds(provider.filterExposed(models)),
    overlay,
    previous,
  );
}

function byId(models: Array<Record<string, any>>, id: string): Record<string, any> {
  const m = models.find((e) => e.id === id);
  expect(m, `entry ${id}`).toBeDefined();
  return m!;
}

// ── resolveApiIds ───────────────────────────────────────────────────────

describe("resolveApiIds", () => {
  it("first alias wins, real ids always reserved", () => {
    const ids = provider.resolveApiIds([
      { id: "real-1", aliases: ["short-1"] },
      { id: "real-2", aliases: ["short-2"] },
    ]);
    expect(ids.get("real-1")).toBe("short-1");
    expect(ids.get("real-2")).toBe("short-2");
  });

  it("alias colliding with another model's real id → real id", () => {
    const ids = provider.resolveApiIds([
      { id: "a", aliases: ["b"] }, // "b" is reserved (real id of model 2)
      { id: "b", aliases: ["c"] },
    ]);
    expect(ids.get("a")).toBe("a");
    expect(ids.get("b")).toBe("c");
  });

  it("duplicate aliases: first model claims, later falls back", () => {
    const ids = provider.resolveApiIds([
      { id: "x", aliases: ["same"] },
      { id: "y", aliases: ["same"] },
    ]);
    expect(ids.get("x")).toBe("same");
    expect(ids.get("y")).toBe("y");
  });
});

// ── filterExposed ───────────────────────────────────────────────────────

describe("filterExposed", () => {
  it("drops auto-exposed HF cache entries, keeps the rest", () => {
    const models: ModelsDataProperty[] = [
      { id: "Qwen/Qwen3-8B", status: { value: "loaded", args: ["--hf-repo", "Qwen/Qwen3-8B"] } },
      { id: "real-1", status: { value: "loaded", args: ["--hf-repo", "someone-else/repo"] } },
      { id: "real-2" },
    ];
    const kept = provider.filterExposed(models).map((m) => m.id);
    expect(kept).toEqual(["real-1", "real-2"]);
  });
});

// ── buildModels: ids, modalities, cost ──────────────────────────────────

describe("buildModels: ids, modalities, cost", () => {
  it("alias becomes the pi id; no alias → real id", () => {
    expect(build().map((m) => m.id)).toEqual(["qwen", "gemma", "real-plain"]);
  });

  it("only text/image modalities survive, missing → text", () => {
    expect(byId(build(), "qwen").input).toEqual(["text", "image"]);
    expect(byId(build(), "gemma").input).toEqual(["text"]); // audio filtered
    expect(byId(build(), "real-plain").input).toEqual(["text"]);
  });

  it("cost is zero for every local model", () => {
    for (const m of build()) {
      expect(m.cost).toEqual({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 });
    }
  });
});

// ── buildModels: context-size fallback chain ────────────────────────────

describe("buildModels: context size", () => {
  it("server-reported wins (meta.n_ctx, meta.n_ctx_train)", () => {
    expect(byId(build(), "qwen").contextWindow).toBe(8192);
    expect(byId(build(), "qwen").maxTokens).toBe(8192);
    // gemma reports 4096, but the overlay overrides it — see overlay tests
  });

  it("unreported falls back to the previous catalog", () => {
    const m = byId(build(), "real-plain");
    expect(m.contextWindow).toBe(32768);
    expect(m.maxTokens).toBe(32768);
  });

  it("unknown stays unknown — the field is omitted, not invented", () => {
    const m = byId(build(MODELS, OVERLAY, []), "real-plain");
    expect(m.contextWindow).toBeUndefined();
    expect(m.maxTokens).toBeUndefined();
  });

  it("router-style --ctx-size args count as reported", () => {
    const models: ModelsDataProperty[] = [
      { id: "real-1", status: { value: "loaded", args: ["--ctx-size", "12288"] } },
    ];
    expect(byId(build(models, {}, []), "real-1").contextWindow).toBe(12288);
  });
});

// ── buildModels: capability overlay ─────────────────────────────────────

describe("buildModels: capability overlay", () => {
  it("effort thinking → reasoning + effort kwargs (var names detected or both)", () => {
    const m = byId(build(), "qwen");
    expect(m.reasoning).toBe(true);
    expect(m.thinkingLevelMap).toBeDefined();
    expect(m.compat.thinkingFormat).toBe("chat-template");
    const kwargs = m.compat.chatTemplateKwargs;
    expect(Object.keys(kwargs).some((k) => k.endsWith("_effort") || k.endsWith("_strength"))).toBe(true);
    expect(Object.values(kwargs)).toEqual([
      { $var: "thinking.effort" },
      { $var: "thinking.effort" },
    ]);
  });

  it("toggle thinking → enable_thinking kwargs", () => {
    const m = byId(build(), "gemma");
    expect(m.reasoning).toBe(true);
    const kwargs = m.compat.chatTemplateKwargs;
    expect(kwargs["enable_thinking"]).toEqual({ $var: "thinking.enabled" });
    expect(kwargs["preserve_thinking"]).toBe(true);
  });

  it("overlay contextWindow overrides the reported size", () => {
    const m = byId(build(), "gemma");
    expect(m.contextWindow).toBe(65536); // reported 4096, overlay wins
    expect(m.maxTokens).toBe(65536);
  });

  it("no overlay entry → base record untouched", () => {
    const m = byId(build(), "real-plain");
    expect(m.reasoning).toBe(false);
    expect(m.compat).toBeUndefined();
    expect(m.thinkingLevelMap).toBeUndefined();
  });

  it("overlay keyed by another server does not apply", () => {
    expect(byId(build(MODELS, { "local-2": OVERLAY[SERVER] }), "qwen").reasoning).toBe(false);
  });
});

// ── Native provider: refreshModels ──────────────────────────────────────

/** A fake pi RefreshModelsContext recording every publication. */
function makeContext(opts: { stored?: any; allowNetwork?: boolean } = {}) {
  const published: any[] = [];
  return {
    stored: opts.stored,
    allowNetwork: opts.allowNetwork ?? true,
    signal: new AbortController().signal,
    // Mirrors pi: a successful publish runs update() so the provider's
    // in-memory catalog reflects what was persisted.
    publish: async (publication: any) => {
      published.push(publication);
      publication.update?.();
      return true;
    },
    published,
  };
}

describe("native provider: refreshModels", () => {
  let httpServer: http.Server;
  let url: string;
  let requests = 0;

  const liveModels: any[] = [
    { id: "real-1", aliases: ["short-1"], architecture: { input_modalities: ["text"] }, meta: { n_ctx: 8192 } },
  ];

  beforeAll(async () => {
    httpServer = http.createServer((_req, res) => {
      requests++;
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ models: liveModels, data: liveModels }));
    });
    await new Promise<void>((resolve) => httpServer.listen(0, "127.0.0.1", resolve));
    url = `http://127.0.0.1:${(httpServer.address() as any).port}`;
    process.env.LLAMA_SERVER_URL = url;
    serverMod.clearCaches();
  });

  afterAll(async () => {
    await new Promise<void>((resolve) => httpServer.close(() => resolve()));
    serverMod.clearCaches();
    provider.clearCatalogStash();
  });

  it("fetches the live catalog, builds pi models, persists them", async () => {
    provider.clearCatalogStash();
    const server = serverMod.resolveServers()[0];
    expect(server.id).toBe(SERVER);
    const p = buildProvider(server);

    const ctx = makeContext();
    await p.refreshModels(ctx);

    expect(requests).toBe(1);
    const models = p.getModels();
    expect(models).toHaveLength(1);
    expect(models[0].id).toBe("short-1"); // alias as the pi id
    expect(models[0].provider).toBe(SERVER);
    expect(models[0].api).toBe("openai-completions");
    expect(models[0].baseUrl).toBe(url + "/v1");
    expect(models[0].contextWindow).toBe(8192);

    const persisted = ctx.published.find((pub) => pub.persist);
    expect(persisted?.persist.models).toEqual(models);
    expect(persisted?.persist.checkedAt).toBeTypeOf("number");
  });

  it("a stashed catalog is consumed instead of fetching", async () => {
    const server = serverMod.resolveServers()[0];
    const p = buildProvider(server);
    requests = 0;
    provider.stashCatalogs([{ server, ready: true, models: liveModels, mode: "router" }]);

    const ctx = makeContext();
    await p.refreshModels(ctx);

    expect(requests).toBe(0); // no network call
    expect(p.getModels()).toHaveLength(1);
    expect(ctx.published.find((pub) => pub.persist)).toBeDefined();
  });

  it("offline refresh (allowNetwork=false) publishes a stashed catalog without fetching", async () => {
    const server = serverMod.resolveServers()[0];
    const p = buildProvider(server);
    requests = 0;
    provider.stashCatalogs([{ server, ready: true, models: liveModels, mode: "router" }]);

    // PI_OFFLINE=1: pi disables the network phase, but the ext's own
    // session-start fetch is already in hand — no store yet, server up.
    const ctx = makeContext({ allowNetwork: false });
    await p.refreshModels(ctx);

    expect(requests).toBe(0);
    expect(p.getModels()).toHaveLength(1);
    expect(ctx.published.find((pub) => pub.persist)).toBeDefined();
  });

  it("offline refresh without a stash restores the stored catalog, fetches nothing", async () => {
    const server = serverMod.resolveServers()[0];
    const p = buildProvider(server);
    requests = 0;
    provider.clearCatalogStash();
    const storedModels = [
      {
        id: "short-1", name: "short-1", provider: SERVER, api: "openai-completions",
        baseUrl: url + "/v1", input: ["text"], contextWindow: 8192,
        reasoning: false,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      },
    ];

    const ctx = makeContext({ allowNetwork: false, stored: { models: storedModels, checkedAt: 1 } });
    await p.refreshModels(ctx);

    expect(requests).toBe(0);
    expect(p.getModels()).toEqual(storedModels);
    expect(ctx.published.find((pub) => pub.persist)).toBeUndefined();
  });

  it("server down → the stored catalog is restored, nothing persisted", async () => {
    const savedUrl = process.env.LLAMA_SERVER_URL;
    process.env.LLAMA_SERVER_URL = "http://127.0.0.1:1"; // dead port
    try {
      const server = serverMod.resolveServers()[0];
      const p = buildProvider(server);
    const storedModels = [
      {
        id: "short-1", name: "short-1", provider: SERVER, api: "openai-completions",
        baseUrl: "http://127.0.0.1:1/v1", input: ["text"], contextWindow: 4096,
        maxTokens: 4096, reasoning: false,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      },
    ];
      const ctx = makeContext({ stored: { models: storedModels, checkedAt: 1 } });
      await p.refreshModels(ctx);

      expect(p.getModels()).toEqual(storedModels); // restored
      expect(ctx.published.find((pub) => pub.persist)).toBeUndefined(); // no write
    } finally {
      process.env.LLAMA_SERVER_URL = savedUrl;
    }
  });

  it("no stored catalog + server down → the models known from metadata are rebuilt and persisted", async () => {
    // Pi's store has no entry for the slot (it was cleared, the provider id
    // changed, or every run so far found the server down). Without a rebuild
    // pi has no model to restore and falls back to another provider with a
    // "Could not restore model" warning.
    const savedUrl = process.env.LLAMA_SERVER_URL;
    const metaFile = join(home, ".pi", "agent", "llama-metadata.json");
    process.env.LLAMA_SERVER_URL = "http://127.0.0.1:1"; // dead port
    try {
      writeFileSync(metaFile, JSON.stringify({
        [SERVER]: {
          "qwen": { thinking: "toggle", contextWindow: 32768 },
          "bare": {},
        },
      }));
      const server = serverMod.resolveServers()[0];
      const p = buildProvider(server);

      const ctx = makeContext(); // no stored catalog
      await p.refreshModels(ctx);

      const models = p.getModels();
      expect(models.map((m) => m.id)).toEqual(["qwen", "bare"]);
      expect(models[0].baseUrl).toBe("http://127.0.0.1:1/v1");
      expect(models[0].contextWindow).toBe(32768);
      expect(models[0].reasoning).toBe(true); // overlay still applies
      expect(models[1].contextWindow).toBeUndefined(); // never invented

      const persisted = ctx.published.find((pub) => pub.persist);
      expect(persisted?.persist.models).toEqual(models); // store repaired
    } finally {
      process.env.LLAMA_SERVER_URL = savedUrl;
      rmSync(metaFile, { force: true });
    }
  });

  it("unchanged catalog → no persistence", async () => {
    provider.clearCatalogStash();
    const server = serverMod.resolveServers()[0];
    const p = buildProvider(server);

    // First refresh publishes the catalog; feed it back as stored state.
    const first = makeContext();
    await p.refreshModels(first);
    const persisted = first.published.find((pub) => pub.persist)!.persist;

    const ctx = makeContext({ stored: persisted });
    await p.refreshModels(ctx);

    expect(ctx.published.find((pub) => pub.persist)).toBeUndefined();
    expect(p.getModels()).toEqual(persisted.models);
  });

  it("a vanished server keeps its stored catalog without touching the network", async () => {
    // The server id is no longer in the live config
    const server = { id: "local-2", name: "Gone", url: "http://127.0.0.1:1" };
    const p = buildProvider(server);
    const storedModels = [
      {
        id: "m1", name: "m1", provider: "local-2", api: "openai-completions",
        baseUrl: "http://127.0.0.1:1/v1", input: ["text"], reasoning: false,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      },
    ];
    const ctx = makeContext({ stored: { models: storedModels, checkedAt: 1 } });
    await p.refreshModels(ctx);

    expect(p.getModels()).toEqual(storedModels);
    expect(ctx.published.find((pub) => pub.persist)).toBeUndefined();
  });

  it("restored store gets the current metadata tuning re-baked", async () => {
    provider.clearCatalogStash();
    const server = { id: "local-2", name: "Gone", url: "http://127.0.0.1:1" };
    const p = buildProvider(server);
    const storedModels = [
      {
        id: "m1", name: "m1", provider: "local-2", api: "openai-completions",
        baseUrl: "http://127.0.0.1:1/v1", input: ["text"], reasoning: false,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        samplingParams: { temperature: 0.9 }, // the tuning as baked when the store was written
      },
    ];
    const metaFile = join(home, ".pi", "agent", "llama-metadata.json");
    try {
      // The overlay is the source of truth for the tuning: it was edited
      // after the store was written, and a vanished server has no fetch path
      writeFileSync(metaFile, JSON.stringify({
        "local-2": { m1: { tuning: { samplingParams: { temperature: 0.3 } } } },
      }));
      const ctx = makeContext({ stored: { models: storedModels, checkedAt: 1 } });
      await p.refreshModels(ctx);

      expect(p.getModels()[0].samplingParams).toEqual({ temperature: 0.3 }); // re-baked
      const persist = ctx.published.find((pub) => pub.persist);
      expect(persist).toBeDefined();
      expect(persist.persist.models[0].samplingParams).toEqual({ temperature: 0.3 });
    } finally {
      rmSync(metaFile, { force: true });
    }
  });
});

describe("native provider: auth", () => {
  it("resolve falls back to the 'local' key + live baseUrl without a credential", async () => {
    const server = serverMod.resolveServers()[0];
    const p: any = provider.createLlamaLinkProvider(server);
    const result = await p.auth.apiKey.resolve({ ctx: {}, signal: new AbortController().signal });
    expect(result.auth.apiKey).toBe("local");
    expect(result.auth.baseUrl).toBe(server.url + "/v1");
    expect(result.source).toBe("settings");
  });

  it("a pi-stored credential wins over the auth.json lookup", async () => {
    const server = serverMod.resolveServers()[0];
    const p: any = provider.createLlamaLinkProvider(server);
    const result = await p.auth.apiKey.resolve({
      ctx: {},
      credential: { type: "api_key", key: "secret-key" },
      signal: new AbortController().signal,
    });
    expect(result.auth.apiKey).toBe("secret-key");
    expect(result.source).toBe("stored credential");
  });

  it("check is undefined for a vanished server", async () => {
    const p: any = provider.createLlamaLinkProvider({ id: "local-2", name: "Gone", url: "http://127.0.0.1:1" });
    await expect(p.auth.apiKey.check({ ctx: {}, signal: new AbortController().signal })).resolves.toBeUndefined();
  });
});
