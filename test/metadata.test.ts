/**
 * metadata.ts: the debounced overlay store, key migration/stale cleanup,
 * overlay application, and lazy /props discovery (against a local HTTP
 * server).
 *
 * HOME is redirected to a temp dir BEFORE importing the module because
 * the METADATA_JSON path binds at module load.
 */
import { describe, it, expect, afterAll, beforeAll, beforeEach } from "vitest";
import { mkdirSync, mkdtempSync, writeFileSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import http from "node:http";

const home = mkdtempSync(join(tmpdir(), "llama-link-metadata-"));
process.env.HOME = home;
const agentDir = join(home, ".pi", "agent");
mkdirSync(agentDir, { recursive: true });
const metadataFile = join(agentDir, "llama-metadata.json");

import type { ModelMetadata } from "../metadata";

const md = await import("../metadata");
const srv = await import("../server");

afterAll(() => {
  md.flushMetadataWrite();
  rmSync(home, { recursive: true, force: true });
});

// One file, one module, a debounced writer: drain what an earlier test queued
// (its timer would otherwise land in the middle of this test) and start empty,
// so no test depends on the order it ran in.
beforeEach(() => {
  md.flushMetadataWrite();
  rmSync(metadataFile, { force: true });
});

describe("loadMetadataOverlay", () => {
  it("missing file → empty overlay", () => {
    rmSync(metadataFile, { force: true }); // independent of test order
    expect(md.loadMetadataOverlay()).toEqual({});
  });

  it("parses the persisted file", () => {
    writeFileSync(metadataFile, JSON.stringify({ "local-1": { "m1": { contextWindow: 4096 } } }));
    expect(md.loadMetadataOverlay()).toEqual({ "local-1": { "m1": { contextWindow: 4096 } } });
    rmSync(metadataFile);
  });
});

describe("persistModelMetadata", () => {
  it("an identical re-persist does not rewrite the file", async () => {
    writeFileSync(metadataFile, JSON.stringify({ "local-1": { "m1": { thinking: "toggle" } } }));
    const before = statSync(metadataFile).mtimeMs;
    await new Promise((r) => setTimeout(r, 20));
    md.persistModelMetadata("local-1", "m1", { thinking: "toggle" });
    md.flushMetadataWrite();
    expect(statSync(metadataFile).mtimeMs).toBe(before);
    rmSync(metadataFile);
  });
  it("merges into existing entries (no full replace)", () => {
    writeFileSync(metadataFile, JSON.stringify({ "local-1": { "m1": { thinking: "toggle" } } }));
    md.persistModelMetadata("local-1", "m1", { contextWindow: 8192 });
    md.flushMetadataWrite();
    expect(JSON.parse(readFileSync(metadataFile, "utf-8"))["local-1"]["m1"]).toEqual({
      thinking: "toggle",
      contextWindow: 8192,
    });
    rmSync(metadataFile);
  });
  it("a new classification replaces the old style's fields and keeps siblings", () => {
    writeFileSync(metadataFile, JSON.stringify({ "local-1": { "m1": {
      thinking: "effort",
      effortLevels: ["low", "medium"],
      effortOffToken: "none",
      effortVarNames: ["thinking_effort"],
      tuning: { samplingParams: { top_k: 20 } },
      contextWindow: 4096,
    } } }));
    md.persistModelMetadata("local-1", "m1", { thinking: "toggle" });
    md.flushMetadataWrite();
    // effort fields described the old template; tuning/contextWindow are unrelated
    expect(JSON.parse(readFileSync(metadataFile, "utf-8"))["local-1"]["m1"]).toEqual({
      thinking: "toggle",
      tuning: { samplingParams: { top_k: 20 } },
      contextWindow: 4096,
    });
    rmSync(metadataFile);
  });

  it("an explicit undefined clears the key, and an emptied entry is dropped", () => {
    writeFileSync(metadataFile, JSON.stringify({ "local-1": { "m1": { thinking: "toggle" } } }));
    md.persistModelMetadata("local-1", "m1", { thinking: undefined });
    md.flushMetadataWrite();
    expect(JSON.parse(readFileSync(metadataFile, "utf-8"))).toEqual({});
    rmSync(metadataFile);
  });

  it("a buffered write is visible to the next read (no lost update)", () => {
    rmSync(metadataFile, { force: true });
    md.persistModelMetadata("local-1", "m1", { contextWindow: 1000 });
    expect(md.loadMetadataOverlay()["local-1"]?.["m1"]).toEqual({ contextWindow: 1000 });
    md.persistModelMetadata("local-1", "m1", { thinking: "toggle" });
    md.flushMetadataWrite();
    expect(JSON.parse(readFileSync(metadataFile, "utf-8"))["local-1"]["m1"]).toEqual({
      contextWindow: 1000,
      thinking: "toggle",
    });
    rmSync(metadataFile);
  });
});

describe("an overlay write that cannot land", () => {
  // A directory sitting at the target path makes the rename fail (EISDIR) the
  // way a read-only fs or a full disk would — deterministically, and without
  // depending on the machine's permissions.
  it("flush reports the failure, keeps the values, and the next flush lands them", () => {
    rmSync(metadataFile, { force: true });
    mkdirSync(metadataFile);
    try {
      md.persistModelMetadata("local-1", "m1", { contextWindow: 2048 });
      const failed = md.flushMetadataWrite();
      expect(failed).toBeTruthy();
      expect(md.getOverlayWriteError()).toBe(failed);
      // An unwritable file must not cost the edit: the session still reads it back.
      expect(md.loadMetadataOverlay()["local-1"]?.["m1"]).toEqual({ contextWindow: 2048 });
    } finally {
      rmSync(metadataFile, { recursive: true });
    }
    // The retry carries the content that the failed write held on to.
    expect(md.flushMetadataWrite()).toBeNull();
    expect(JSON.parse(readFileSync(metadataFile, "utf-8"))["local-1"]["m1"]).toEqual({ contextWindow: 2048 });
    expect(md.getOverlayWriteError()).toBeNull();
  });

  it("the debounce timer swallows the failure — an escaped throw would exit pi", async () => {
    rmSync(metadataFile, { force: true });
    mkdirSync(metadataFile);
    const escaped: unknown[] = [];
    const collect = (err: unknown): void => { escaped.push(err); };
    // Registered listeners replace Node's fatal default for the duration, so an
    // escaped error lands here instead of ending the test process.
    process.on("uncaughtException", collect);
    process.on("unhandledRejection", collect);
    try {
      md.persistModelMetadata("local-1", "m1", { contextWindow: 3000 });
      await new Promise((r) => setTimeout(r, md.METADATA_DEBOUNCE_MS + 300));
      expect(escaped).toEqual([]);
      expect(md.getOverlayWriteError()).toBeTruthy();
      expect(md.loadMetadataOverlay()["local-1"]?.["m1"]).toEqual({ contextWindow: 3000 });
    } finally {
      process.off("uncaughtException", collect);
      process.off("unhandledRejection", collect);
      rmSync(metadataFile, { recursive: true });
      md.flushMetadataWrite(); // drain the pending content for the tests below
    }
  });
});

describe("migrateMetadataKeys", () => {
  it("re-keys real ids to alias ids, alias-keyed entries win", () => {
    const overlay: ModelMetadata = {
      "local-1": {
        "real-a": { contextWindow: 100 },
        "alias-b": { contextWindow: 200 }, // pre-existing alias entry
        "real-b": { contextWindow: 300 },
      },
    };
    const apiIds = new Map([["real-a", "alias-a"], ["real-b", "alias-b"]]);
    expect(md.migrateMetadataKeys(overlay, "local-1", apiIds)).toBe(true);
    expect(overlay["local-1"]).toEqual({
      "alias-a": { contextWindow: 100 },
      "alias-b": { contextWindow: 200 },
    });
  });

  it("no change when ids are unchanged or server unknown", () => {
    const overlay: ModelMetadata = { "local-1": { "a": {} } };
    expect(md.migrateMetadataKeys(overlay, "local-1", new Map([["a", "a"]]))).toBe(false);
    expect(md.migrateMetadataKeys(overlay, "other", new Map([["x", "y"]]))).toBe(false);
  });
});

describe("cleanupStaleMetadata", () => {
  it("prunes removed models, keeps unreachable servers, drops empty entries", () => {
    const overlay: ModelMetadata = {
      "local-1": { "kept": {}, "gone": {} },
      "local-2": { "whatever": {} }, // unreachable — untouched
      "local-3": {}, // reachable but no valid models
    };
    const valid = new Map([["local-1", new Set(["kept"])]]);
    md.cleanupStaleMetadata(overlay, valid, ["local-1", "local-3"]);
    expect(overlay).toEqual({
      "local-1": { kept: {} },
      "local-2": { whatever: {} },
    });
  });
});

describe("applyMetadataOverlay", () => {
  it("effort entry → thinking config with levels/aliases/off", () => {
    const model: Record<string, any> = { id: "m1" };
    const overlay: ModelMetadata = {
      "local-1": {
        "m1": {
          thinking: "effort",
          effortLevels: ["xhigh", "medium", "low"],
          effortAliases: { high: "xhigh" },
          effortOff: true,
        },
      },
    };
    md.applyMetadataOverlay(model, "local-1", overlay);
    expect(model.reasoning).toBe(true);
    expect(model.thinkingLevelMap.off).toBe("none"); // off path enabled
    expect(model.compat.chatTemplateKwargs["enable_thinking"]).toBeDefined();
  });

  it("toggle entry → enable_thinking toggle; contextWindow overrides both caps", () => {
    const model: Record<string, any> = { id: "m1", contextWindow: 4096, maxTokens: 4096 };
    const overlay: ModelMetadata = {
      "local-1": { "m1": { thinking: "toggle", contextWindow: 32768 } },
    };
    md.applyMetadataOverlay(model, "local-1", overlay);
    expect(model.compat.chatTemplateKwargs["enable_thinking"]).toEqual({ "$var": "thinking.enabled" });
    expect(model.contextWindow).toBe(32768);
    expect(model.maxTokens).toBe(32768);
  });

  it("effortVarNames: only the variable the template reads is emitted", () => {
    const model: Record<string, any> = { id: "m1" };
    md.applyMetadataOverlay(model, "local-1", {
      "local-1": {
        "m1": {
          thinking: "effort",
          effortLevels: ["low", "medium"],
          effortOff: true,
          effortOffToken: "none",
          effortVarNames: ["thinking_effort"],
        },
      },
    });
    const kwargs = model.compat.chatTemplateKwargs;
    expect(kwargs["thinking_effort"]).toEqual({ "$var": "thinking.effort" });
    expect(kwargs["reasoning_effort"]).toBeUndefined();
    expect(kwargs["reasoning_strength"]).toBeUndefined();
  });

  it("no entry → model untouched", () => {
    const model: Record<string, any> = { id: "unknown" };
    md.applyMetadataOverlay(model, "local-1", { "local-1": {} });
    expect(model).toEqual({ id: "unknown" });
  });

  it("tuning is baked into the model record (flat + per-level)", () => {
    const model: Record<string, any> = { id: "m1", samplingParams: { temperature: 0.9 } };
    const overlay: ModelMetadata = {
      "local-1": {
        "m1": {
          tuning: {
            samplingParams: { top_k: 20 },
            samplingParamsByThinkingLevel: { high: { temperature: 0.3 } },
          },
        },
      },
    };
    md.applyMetadataOverlay(model, "local-1", overlay);
    expect(model.samplingParams).toEqual({ top_k: 20 }); // replaced, not merged
    expect(model.samplingParamsByThinkingLevel).toEqual({ high: { temperature: 0.3 } });
  });
});

describe("discoverModelMetadata (integration, local HTTP server)", () => {
  let server: http.Server;
  let requests = 0;
  const seen: Array<{ notify?: string; status?: string; updated?: boolean }> = [];

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      if (req.url?.startsWith("/props")) {
        requests++;
        res.setHeader("content-type", "application/json");
        res.end(
          JSON.stringify({
            is_sleeping: false,
            chat_template: "{%- if enable_thinking is defined -%}x{%- endif -%}",
            default_generation_settings: { n_ctx: 12345 },
          }),
        );
        return;
      }
      res.statusCode = 404;
      res.end();
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const port = (server.address() as any).port;
    process.env.LLAMA_SERVER_URL = `http://127.0.0.1:${port}`;
  });

  // The server list is chosen by LLAMA_SERVER_URL, which the other discovery
  // describe points somewhere else: pin it (and drop the settings cache) per test
  // so the two cannot interfere in any order.
  beforeEach(() => {
    process.env.LLAMA_SERVER_URL = `http://127.0.0.1:${(server.address() as any).port}`;
    srv.resetSettingsCache();
  });

  afterAll(async () => {
    delete process.env.LLAMA_SERVER_URL;
    await new Promise<void>((resolve) => server.close(() => resolve()));
  });

  it("fetches /props, classifies the style, persists, and triggers onUpdated", async () => {
    const before = requests; // whatever earlier tests fetched
    await md.discoverModelMetadata("local-1", "disc-model", {
      notify: (msg) => { seen.push({ notify: msg }); },
      onStatus: (s) => { seen.push({ status: s }); },
      onUpdated: () => { seen.push({ updated: true }); },
    });
    expect(requests).toBe(before + 1); // this model, fetched once
    md.flushMetadataWrite();
    const stored = JSON.parse(readFileSync(metadataFile, "utf-8"));
    expect(stored["local-1"]["disc-model"]).toEqual({
      thinking: "toggle",
      contextWindow: 12345,
    });
    expect(seen.some((s) => s.updated)).toBe(true);
  });

  it("does not re-fetch an already-discovered model", async () => {
    await md.discoverModelMetadata("local-1", "disc-model"); // first call if order shuffled it here
    const before = requests;
    await md.discoverModelMetadata("local-1", "disc-model");
    expect(requests).toBe(before);
  });

  it("unknown server id → no fetch", async () => {
    const before = requests;
    await md.discoverModelMetadata("nope", "whatever");
    expect(requests).toBe(before);
  });
});

// A second fake: an effort template, so the names the template reads (not the
// two standard ones) are what lands in the overlay.
describe("discoverModelMetadata (effort template)", () => {
  let server2: http.Server;

  beforeAll(async () => {
    server2 = http.createServer((req, res) => {
      if (req.url?.startsWith("/props")) {
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify({
          is_sleeping: false,
          chat_template: [
            "{%- if thinking_effort is not defined -%}{%- set thinking_effort = 'low' -%}{%- endif -%}",
            "{%- if thinking_effort in ['low', 'high'] -%}think{%- endif -%}",
          ].join("\n"),
          default_generation_settings: { n_ctx: 8192 },
        }));
        return;
      }
      res.statusCode = 404;
      res.end();
    });
    await new Promise<void>((resolve) => server2.listen(0, "127.0.0.1", resolve));
    process.env.LLAMA_SERVER_URL = `http://127.0.0.1:${(server2.address() as any).port}`;
    // server.ts memoizes settings in module scope: drop the previous fake's URL
    srv.resetSettingsCache();
  });

  beforeEach(() => {
    process.env.LLAMA_SERVER_URL = `http://127.0.0.1:${(server2.address() as any).port}`;
    srv.resetSettingsCache();
  });

  afterAll(async () => {
    delete process.env.LLAMA_SERVER_URL;
    (await import("../server")).resetSettingsCache();
    await new Promise<void>((resolve) => server2.close(() => resolve()));
  });

  it("persists the effort variable names the template reads", async () => {
    rmSync(metadataFile, { force: true });
    await md.discoverModelMetadata("local-1", "effort-model");
    md.flushMetadataWrite();
    expect(JSON.parse(readFileSync(metadataFile, "utf-8"))["local-1"]["effort-model"]).toMatchObject({
      thinking: "effort",
      effortLevels: ["low", "high"],
      effortVarNames: ["thinking_effort"],
    });
    rmSync(metadataFile);
  });

  it("onUpdated already finds the overlay on disk (flush before the re-sync)", async () => {
    rmSync(metadataFile, { force: true });
    let onDisk: any;
    await md.discoverModelMetadata("local-1", "flush-model", {
      // The re-sync rebuilds the catalog from disk, so the write has to be there
      onUpdated: () => { onDisk = JSON.parse(readFileSync(metadataFile, "utf-8")); },
    });
    expect(onDisk["local-1"]["flush-model"]).toMatchObject({ thinking: "effort" });
    rmSync(metadataFile);
  });
});
