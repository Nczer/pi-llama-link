/**
 * server.ts pure parts: metrics parsing, context
 * size resolution, model matching, mode detection, error extraction,
 * api-key resolution, and server resolution.
 *
 * HOME is redirected to a temp dir BEFORE importing the module because
 * ext-settings binds SETTINGS_PATH at module load.
 */
import { describe, it, expect, afterAll } from "vitest";
import { mkdirSync, mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const home = mkdtempSync(join(tmpdir(), "llama-link-server-"));
process.env.HOME = home;
const agentDir = join(home, ".pi", "agent");
mkdirSync(agentDir, { recursive: true });

const server = await import("../server");

afterAll(() => {
  delete process.env.LLAMA_SERVER_URL;
  rmSync(home, { recursive: true, force: true });
});

describe("parseSseStream", () => {
  const streamOf = (chunks: string[]) =>
    new ReadableStream<Uint8Array>({
      start(controller) {
        const enc = new TextEncoder();
        for (const c of chunks) controller.enqueue(enc.encode(c));
        controller.close();
      },
    });

  it("reassembles events split across chunks", async () => {
    const res = new Response(streamOf(['data: {"a":1}\n\nda', 'ta: {"b":2}\n\n']));
    const out: string[] = [];
    for await (const s of server.parseSseStream(res)) out.push(s);
    expect(out).toEqual(['{"a":1}', '{"b":2}']);
  });

  it("flushes a final event without a trailing blank line", async () => {
    const res = new Response(streamOf(['data: {"a":1}\n\ndata: {"b":2}\n']));
    const out: string[] = [];
    for await (const s of server.parseSseStream(res)) out.push(s);
    expect(out).toEqual(['{"a":1}', '{"b":2}']);
  });

  it("no body → yields nothing", async () => {
    const res = new Response(null);
    const out: string[] = [];
    for await (const s of server.parseSseStream(res)) out.push(s);
    expect(out).toEqual([]);
  });
});

describe("extractError", () => {
  it("pulls llama.cpp error.message", () => {
    expect(server.extractError({ error: { code: 400, message: "model not found" } }, "fb")).toBe(
      "model not found",
    );
  });
  it("falls back on non-object or missing message", () => {
    expect(server.extractError("nope", "fb")).toBe("fb");
    expect(server.extractError(null, "fb")).toBe("fb");
    expect(server.extractError({ error: {} }, "fb")).toBe("fb");
  });
});

describe("detectMode", () => {
  it("models key present → single, absent → router", () => {
    expect(server.detectMode({ data: [] } as any)).toBe("router");
    expect(server.detectMode({ models: [], data: [] } as any)).toBe("single");
  });
});

describe("parsePrometheusMetrics", () => {
  const sample = [
    "# HELP llamacpp_kv_cache_usage_ratio usage ratio",
    "# TYPE llamacpp_kv_cache_tokens counter",
    "llamacpp:kv_cache_usage_ratio 0.42",
    "llamacpp:kv_cache_tokens 1234",
    "llamacpp:prompt_tokens_seconds 1500.5",
    "llamacpp:predicted_tokens_seconds 42.5",
    "llamacpp:requests_processing 2",
    "llamacpp:requests_deferred 0",
    "llamacpp:other_metric 99",
    "unrelated 1",
    "",
  ].join("\n");

  it("maps llamacpp:* gauges, skips comments/unknown lines", () => {
    // The kv_cache lines stay in the sample as a guard: llama.cpp removed those
    // metrics in 797f2ac06 (#13660), so nothing may map or render them again.
    expect(server.parsePrometheusMetrics(sample)).toEqual({
      prompt_tokens_per_second: 1500.5,
      predicted_tokens_per_second: 42.5,
      requests_processing: 2,
      requests_deferred: 0,
    });
  });

  it("empty text → all null", () => {
    const m = server.parsePrometheusMetrics("");
    expect(m.prompt_tokens_per_second).toBeNull();
    expect(m.requests_processing).toBeNull();
  });
});

describe("resolveContextSize", () => {
  const m = (over: Record<string, unknown>) => ({ id: "x", ...over });
  it("router args: --ctx-size and -c flags", () => {
    expect(server.resolveContextSize(m({ status: { value: "loaded", args: ["--ctx-size", "16384"] } }))).toBe(
      16384,
    );
    expect(server.resolveContextSize(m({ status: { value: "loaded", args: ["-c", "8192"] } }))).toBe(8192);
  });
  it("router args: the --flag=value spelling", () => {
    expect(server.resolveContextSize(m({ status: { value: "loaded", args: ["--ctx-size=65536"] } }))).toBe(65536);
  });
  it("flag without a value is unknown, not a guess", () => {
    expect(server.resolveContextSize(m({ status: { value: "loaded", args: ["--fit-ctx"] } }))).toBeNull();
  });
  it("a zero in the args is not a context size", () => {
    // A 0 here became the model's contextWindow and pi sized the session around it
    expect(
      server.resolveContextSize(m({ status: { value: "loaded", args: ["-c", "0"] }, meta: { n_ctx_train: 128000 } })),
    ).toBe(128000);
    expect(server.resolveContextSize(m({ status: { value: "loaded", args: ["-c", "0"] } }))).toBeNull();
  });
  it("single-mode meta.n_ctx, then n_ctx_train, otherwise null", () => {
    expect(server.resolveContextSize(m({ meta: { n_ctx: 4096, n_ctx_train: 128000 } }))).toBe(4096);
    expect(server.resolveContextSize(m({ meta: { n_ctx: 0, n_ctx_train: 128000 } }))).toBe(128000);
    // The old 32768 fallback ended up in models.json as the model's
    // contextWindow, so pi sized the session around an invented number.
    expect(server.resolveContextSize(m({}))).toBeNull();
  });
});

describe("slot progress", () => {
  it("sums decoded and remaining across next_token entries", () => {
    expect(
      server.slotTokenProgress({
        is_processing: true,
        n_ctx: 8192,
        next_token: [{ n_decoded: 10, n_remain: 100 }, { n_decoded: 5, n_remain: 50 }],
      }),
    ).toEqual({ decoded: 15, remain: 150 });
  });

  it("handles the legacy single-object form and an idle slot", () => {
    expect(server.slotTokenProgress({ is_processing: true, n_ctx: 8192, next_token: { n_decoded: 7, n_remain: 3 } })).toEqual({ decoded: 7, remain: 3 });
    expect(server.slotTokenProgress({ is_processing: false, n_ctx: 8192 })).toEqual({ decoded: 0, remain: 0 });
  });

  it("aggregates remaining across every active slot, not just the last one", async () => {
    const inspector = new server.ModelInspector({ id: "local-1", name: "Local", url: "http://127.0.0.1:8080" });
    (inspector as any).cachedSlots.set("", [
      { is_processing: true, n_ctx: 8192, next_token: [{ n_decoded: 100, n_remain: 900 }] },
      { is_processing: true, n_ctx: 8192, next_token: [{ n_decoded: 200, n_remain: 800 }] },
      { is_processing: false, n_ctx: 8192 },
    ]);
    expect(inspector.getSlotInfo()).toEqual({ decoded: 300, remain: 1700, totalSlots: 3, activeSlots: 2 });
  });

  it("contextSize reports null for a model the server did not report", () => {
    const inspector = new server.ModelInspector(
      { id: "local-1", name: "Local", url: "http://127.0.0.1:8080" },
      { data: [{ id: "m1", meta: { n_ctx: 4096 } }], mode: "single" },
    );
    expect(inspector.contextSize("m1")).toBe(4096);
    expect(inspector.contextSize("absent")).toBeNull();
  });
});

describe("isAutoExposedCacheEntry", () => {
  it("true when --hf-repo arg equals the model id", () => {
    expect(
      server.isAutoExposedCacheEntry({
        id: "org/repo",
        status: { value: "loaded", args: ["--hf-repo", "org/repo", "-c", "4096"] },
      }),
    ).toBe(true);
  });
  it("false otherwise", () => {
    expect(
      server.isAutoExposedCacheEntry({
        id: "org/repo",
        status: { value: "loaded", args: ["--hf-repo", "other/repo"] },
      }),
    ).toBe(false);
    expect(server.isAutoExposedCacheEntry({ id: "org/repo" })).toBe(false);
  });
});

describe("matchModel", () => {
  it("matches id or alias", () => {
    expect(server.matchModel({ id: "real", aliases: ["short"] }, "real")).toBe(true);
    expect(server.matchModel({ id: "real", aliases: ["short"] }, "short")).toBe(true);
    expect(server.matchModel({ id: "real", aliases: ["short"] }, "other")).toBe(false);
    expect(server.matchModel({ id: "real" }, "short")).toBe(false);
  });
});

describe("resolveServers", () => {
  it("no settings file → single local server at the default url", () => {
    // Independent of test order: this asserts the no-file case, so start there.
    rmSync(join(agentDir, "settings-ext.json"), { force: true });
    server.resetSettingsCache();
    const servers = server.resolveServers();
    expect(servers).toHaveLength(1);
    expect(servers[0].id).toBe("local-1");
    expect(servers[0].url).toBe("http://127.0.0.1:9931");
    expect(servers[0].name).toBe("Local 1 (127.0.0.1:9931)");
  });

  it("settings secondaryUrl adds the second server (trailing slash stripped)", () => {
    writeFileSync(join(agentDir, "settings-ext.json"), JSON.stringify({ "llama-link": { secondaryUrl: "http://backup:9999/" } }));
    server.resetSettingsCache();
    const servers = server.resolveServers();
    expect(servers.map((s) => s.id)).toEqual(["local-1", "local-2"]);
    expect(servers[1].url).toBe("http://backup:9999");
    expect(servers[1].name).toBe("Local 2 (backup:9999)");
  });

  it("LLAMA_SERVER_URL env overrides the local url", () => {
    process.env.LLAMA_SERVER_URL = "http://override:1234//";
    const servers = server.resolveServers();
    expect(servers[0].url).toBe("http://override:1234");
    expect(servers[0].name).toBe("Local 1 (override:1234)");
    delete process.env.LLAMA_SERVER_URL;
  });

  it("an edit to settings-ext.json is picked up with no cache reset", () => {
    // The cache re-reads when the file changes (mtime + size), so moving a slot in
    // settings needs no /reload — and a command run later in the SAME session sees
    // it, not only the next session_start.
    writeFileSync(join(agentDir, "settings-ext.json"), JSON.stringify({ "llama-link": { serverUrl: "http://moved:1" } }));
    expect(server.resolveServers()[0].url).toBe("http://moved:1");
  });
});

describe("resolveApiKey", () => {
  it("placeholder when auth.json is absent, recovered once it appears", () => {
    expect(server.resolveApiKey("local-1")).toBe(server.API_KEY_PLACEHOLDER);
    // The auth.json cache keys on (ino, mtimeMs, size) instead of being
    // per-session, so a key fixed mid-session is picked up by the next command
    // — no /reload and no cache reset needed.
    writeFileSync(join(agentDir, "auth.json"), JSON.stringify({ "local-1": { key: "k-cpp" } }));
    expect(server.resolveApiKey("local-1")).toBe("k-cpp");
  });

  it("only the server's own key — a sibling slot's key is never borrowed", () => {
    // auth.json (written above) has local-1 only: local-2 gets no key, which is
    // what makes pi report "no API key configured" instead of a 401 from the
    // other server. Mirrors hasStoredCredential's exact-id lookup.
    expect(server.resolveApiKey("local-2")).toBe(server.API_KEY_PLACEHOLDER);
    writeFileSync(join(agentDir, "auth.json"), JSON.stringify({ "local-1": { key: "k-srv" } }));
    server.clearCaches(); // local-1 is cached from this session's first read
    expect(server.resolveApiKey("local-1")).toBe("k-srv");
  });
});

describe("hasStoredCredential", () => {
  it("true only for a well-formed api_key credential under the exact id", () => {
    writeFileSync(join(agentDir, "auth.json"), JSON.stringify({
      "local-1": { type: "api_key", key: "k" },
      "local-2": { type: "api_key" }, // no key
      "local-3": { type: "oauth", access: "a", refresh: "r", expires: 1 }, // not api_key (stale slot id)
      "other": { key: "no-type" }, // pi rejects entries without type
    }));
    expect(server.hasStoredCredential("local-1")).toBe(true);
    expect(server.hasStoredCredential("local-2")).toBe(false);
    expect(server.hasStoredCredential("local-3")).toBe(false);
    expect(server.hasStoredCredential("other")).toBe(false);
    rmSync(join(agentDir, "auth.json"));
    expect(server.hasStoredCredential("local-1")).toBe(false);
  });
});


describe("auth refusals are not outages", () => {
  const realFetch = globalThis.fetch;
  const refused = () =>
    new Response(JSON.stringify({ error: { type: "authentication_error", message: "missing or wrong API key" } }), {
      status: 401,
      headers: { "Content-Type": "application/json" },
    });

  /** Point local-1 at a stubbed endpoint, run, and leave no state behind. */
  const withStub = async <T>(fetchImpl: () => Promise<Response> | Response, fn: () => Promise<T>): Promise<T> => {
    (globalThis as any).fetch = async () => fetchImpl();
    process.env.LLAMA_SERVER_URL = "http://127.0.0.1:1"; // never dialed: fetch is stubbed
    server.resetSettingsCache();
    try {
      return await fn();
    } finally {
      globalThis.fetch = realFetch;
      delete process.env.LLAMA_SERVER_URL;
      server.clearCaches();
    }
  };

  it("rpc carries the status code, so isAuthError can read it", async () => {
    await withStub(refused, async () => {
      const [cfg] = server.resolveServers();
      const err = await server.rpc(cfg, "/models").then(() => null, (e: unknown) => e);
      expect((err as Error).message).toBe("missing or wrong API key");
      expect((err as any).httpStatus).toBe(401);
      expect(server.isAuthError(err)).toBe(true);
    });
  });

  it("isAuthError is false for a non-answer and for an unrelated status", () => {
    expect(server.isAuthError(new Error("Connection failed: fetch failed"))).toBe(false);
    expect(server.isAuthError(undefined)).toBe(false);
    expect(server.isAuthError({ httpStatus: 404 })).toBe(false);
    expect(server.isAuthError({ httpStatus: 403 })).toBe(true);
  });

  it("gatherServers: a refusal is ready false, needsKey true", async () => {
    await withStub(refused, async () => {
      const [info] = await server.gatherServers();
      expect(info.ready).toBe(false);
      expect(info.needsKey).toBe(true);
    });
  });

  it("gatherServers: nothing listening is needsKey false", async () => {
    await withStub(() => {
      throw new TypeError("fetch failed");
    }, async () => {
      const [info] = await server.gatherServers();
      expect(info.ready).toBe(false);
      expect(info.needsKey).toBe(false);
    });
  });
});
