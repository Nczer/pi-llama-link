/**
 * provider.ts: the pure model builder — alias ids, context-size fallback
 * chain, HF-cache filtering, capability overlay, sampling carry.
 *
 * No I/O: overlay and previous catalog are passed in as fixtures, so no
 * HOME redirection is needed.
 */
import { describe, it, expect } from "vitest";
import { resolveApiIds, buildModels, filterExposed } from "../provider";
import type { ModelMetadata } from "../metadata";
import type { ModelsDataProperty } from "../server";

const SERVER = "llama-cpp";

// ── Fixtures ────────────────────────────────────────────────────────────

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
  { id: "real-plain", contextWindow: 32768, maxTokens: 32768, samplingParams: { temperature: 1, top_k: 64 } },
  { id: "qwen" },
];

function build(
  models: ModelsDataProperty[] = MODELS,
  overlay: ModelMetadata = OVERLAY,
  previous: Array<Record<string, any>> = PREVIOUS,
) {
  return buildModels(SERVER, filterExposed(models), resolveApiIds(filterExposed(models)), overlay, previous);
}

function byId(models: Array<Record<string, any>>, id: string): Record<string, any> {
  const m = models.find((e) => e.id === id);
  expect(m, `entry ${id}`).toBeDefined();
  return m!;
}

// ── resolveApiIds ───────────────────────────────────────────────────────

describe("resolveApiIds", () => {
  it("first alias wins, real ids always reserved", () => {
    const ids = resolveApiIds([
      { id: "real-1", aliases: ["short-1"] },
      { id: "real-2", aliases: ["short-2"] },
    ]);
    expect(ids.get("real-1")).toBe("short-1");
    expect(ids.get("real-2")).toBe("short-2");
  });

  it("alias colliding with another model's real id → real id", () => {
    const ids = resolveApiIds([
      { id: "a", aliases: ["b"] }, // "b" is reserved (real id of model 2)
      { id: "b", aliases: ["c"] },
    ]);
    expect(ids.get("a")).toBe("a");
    expect(ids.get("b")).toBe("c");
  });

  it("duplicate aliases: first model claims, later falls back", () => {
    const ids = resolveApiIds([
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
    const kept = filterExposed(models).map((m) => m.id);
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
    expect(byId(build(MODELS, { "llama-cpp-remote": OVERLAY[SERVER] }), "qwen").reasoning).toBe(false);
  });
});

// ── buildModels: sampling carry ─────────────────────────────────────────

describe("buildModels: sampling carry", () => {
  it("hand-written sampling fields survive a rebuild", () => {
    const m = byId(build(), "real-plain");
    expect(m.samplingParams).toEqual({ temperature: 1, top_k: 64 });
  });

  it("no previous → nothing carried", () => {
    expect(byId(build(MODELS, OVERLAY, []), "real-plain").samplingParams).toBeUndefined();
  });
});
