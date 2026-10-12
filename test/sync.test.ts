/**
 * sync.ts: the one-time legacy migration (models.json → native providers)
 * plus the models.json reader/writer used by /llama-sampling (modelOverrides
 * is the only llama-owned models.json content left).
 *
 * HOME is redirected to a temp dir BEFORE importing the module because
 * the MODELS_JSON path binds at module load.
 */
import { describe, it, expect, afterAll } from "vitest";
import { writeFileSync, readFileSync, rmSync, mkdirSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setSampling } from "../sampling";

const home = mkdtempSync(join(tmpdir(), "llama-link-sync-"));
process.env.HOME = home;
const agentDir = join(home, ".pi", "agent");
mkdirSync(agentDir, { recursive: true });
const modelsFile = join(agentDir, "models.json");

const sync = await import("../sync");

afterAll(() => {
  rmSync(home, { recursive: true, force: true });
});

// ── migrateLegacyModelsJson ─────────────────────────────────────────────

describe("migrateLegacyModelsJson", () => {
  const writeModels = (obj: any) => writeFileSync(modelsFile, JSON.stringify(obj));
  const readModels = () => JSON.parse(readFileSync(modelsFile, "utf-8"));

  afterAll(() => rmSync(modelsFile, { force: true }));

  it("drops a legacy provider block written by the old sync", () => {
    writeModels({
      providers: {
        "llama-cpp": {
          apiKey: "sk-placeholder",
          baseUrl: "http://127.0.0.1:9931/v1",
          api: "openai-completions",
          models: [{ id: "short-1", input: ["text"], reasoning: false }],
        },
        ollama: { baseUrl: "http://127.0.0.1:11434/v1", models: [{ id: "keep" }] },
      },
    });
    const notes = sync.migrateLegacyModelsJson();
    expect(notes).toHaveLength(1);
    expect(notes[0]).toContain("llama-cpp");
    const file = readModels();
    expect(file.providers["llama-cpp"]).toBeUndefined();
    expect(file.providers.ollama.models[0].id).toBe("keep");
  });

  it("keeps user-owned keys (modelOverrides, headers), drops the synced ones", () => {
    writeModels({
      providers: {
        "llama-cpp-remote": {
          apiKey: "sk-x",
          baseUrl: "http://10.0.0.2:8080/v1",
          api: "openai-completions",
          models: [{ id: "m1" }],
          headers: { "x-user": "keep me" },
          modelOverrides: { m1: { samplingParams: { temperature: 0.5 } } },
        },
      },
    });
    const notes = sync.migrateLegacyModelsJson();
    expect(notes[0]).toContain("modelOverrides");
    expect(readModels().providers["llama-cpp-remote"]).toEqual({
      headers: { "x-user": "keep me" },
      modelOverrides: { m1: { samplingParams: { temperature: 0.5 } } },
    });
  });

  it("an unparsable file is left untouched, with a note", () => {
    const broken = "{ providers: not json";
    // Raw write — writeModels would JSON-encode the string into valid JSON.
    writeFileSync(modelsFile, broken);
    const notes = sync.migrateLegacyModelsJson();
    expect(notes).toHaveLength(1);
    expect(notes[0]).toContain("could not be parsed");
    expect(readFileSync(modelsFile, "utf-8")).toBe(broken);
  });

  it("idempotent: a run with nothing to do changes nothing", () => {
    writeModels({ providers: { ollama: { models: [{ id: "keep" }] } } });
    expect(sync.migrateLegacyModelsJson()).toEqual([]);
    expect(readModels()).toEqual({ providers: { ollama: { models: [{ id: "keep" }] } } });
  });

  it("no file → nothing to do", () => {
    rmSync(modelsFile, { force: true });
    expect(sync.migrateLegacyModelsJson()).toEqual([]);
  });
});

// ── patchModelsJson (the /llama-sampling editor's write path) ───────────

describe("patchModelsJson", () => {
  afterAll(() => rmSync(modelsFile, { force: true }));

  it("writes a mutation into modelOverrides", () => {
    writeFileSync(modelsFile, JSON.stringify({ providers: { "llama-cpp": {} } }));
    expect(sync.patchModelsJson((cfg) => setSampling(cfg, "llama-cpp", "m1", "off", "top_k", 20))).toBe(true);
    expect(JSON.parse(readFileSync(modelsFile, "utf-8")).providers["llama-cpp"].modelOverrides)
      .toEqual({ m1: { samplingParamsByThinkingLevel: { off: { top_k: 20 } } } });
  });

  it("a no-op mutate does not touch the file", () => {
    const before = JSON.stringify({ providers: { "llama-cpp": {} } });
    writeFileSync(modelsFile, before);
    expect(sync.patchModelsJson(() => false)).toBe(false);
    expect(readFileSync(modelsFile, "utf-8")).toBe(before);
  });

  it("refuses an unparsable models.json instead of replacing it", () => {
    const broken = "{ providers: this is not json";
    writeFileSync(modelsFile, broken);
    expect(sync.patchModelsJson((cfg) => setSampling(cfg, "llama-cpp", "m1", "all", "top_k", 20))).toBe(false);
    expect(sync.modelsJsonUnreadable()).toBe(true);
    expect(readFileSync(modelsFile, "utf-8")).toBe(broken);
  });
});

// ── Parsing tolerance ───────────────────────────────────────────────────

describe("parsing tolerance", () => {
  afterAll(() => rmSync(modelsFile, { force: true }));

  it("comments, BOM and trailing commas read the way pi reads them", () => {
    writeFileSync(
      modelsFile,
      "\uFEFF{\n  // my own provider\n  \"providers\": {\n    \"ollama\": { \"baseUrl\": \"http://127.0.0.1:11434/v1\", \"models\": [{ \"id\": \"keep\" }], },\n  },\n}\n",
    );
    expect(sync.readModelsJson().providers.ollama.models[0].id).toBe("keep");
  });

  it("a // inside a string is not eaten", () => {
    writeFileSync(modelsFile, JSON.stringify({ providers: { ollama: { apiKey: "//not-a-comment" } } }));
    expect(sync.readModelsJson().providers.ollama.apiKey).toBe("//not-a-comment");
  });
});
