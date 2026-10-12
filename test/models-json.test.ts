/**
 * models-json.ts: the read-only, pi-tolerant view of ~/.pi/agent/models.json
 * (the only use: the hand-written modelOverrides layer that /llama-sampling
 * shows and yields to). llama-link never writes the file.
 *
 * HOME is redirected to a temp dir BEFORE importing the module because
 * the MODELS_JSON path binds at module load.
 */
import { describe, it, expect, afterAll } from "vitest";
import { writeFileSync, rmSync, mkdirSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const home = mkdtempSync(join(tmpdir(), "llama-link-models-json-"));
process.env.HOME = home;
const agentDir = join(home, ".pi", "agent");
mkdirSync(agentDir, { recursive: true });
const modelsFile = join(agentDir, "models.json");

const mj = await import("../models-json");

afterAll(() => {
  rmSync(home, { recursive: true, force: true });
});

describe("readModelsJson", () => {
  afterAll(() => rmSync(modelsFile, { force: true }));

  it("reads a plain file", () => {
    writeFileSync(modelsFile, JSON.stringify({ providers: { "llama-cpp": { modelOverrides: { m1: { samplingParams: { top_k: 20 } } } } } }));
    expect(mj.readModelsJson()).toEqual({ providers: { "llama-cpp": { modelOverrides: { m1: { samplingParams: { top_k: 20 } } } } } });
  });

  it("comments, BOM and trailing commas read the way pi reads them", () => {
    writeFileSync(
      modelsFile,
      "\uFEFF{\n  // my own provider\n  \"providers\": {\n    \"ollama\": { \"baseUrl\": \"http://127.0.0.1:11434/v1\", \"models\": [{ \"id\": \"keep\" }], },\n  },\n}\n",
    );
    expect(mj.readModelsJson().providers.ollama.models[0].id).toBe("keep");
  });

  it("a // inside a string is not eaten", () => {
    writeFileSync(modelsFile, JSON.stringify({ providers: { ollama: { apiKey: "//not-a-comment" } } }));
    expect(mj.readModelsJson().providers.ollama.apiKey).toBe("//not-a-comment");
  });

  it("a missing file reads as empty", () => {
    rmSync(modelsFile, { force: true });
    expect(mj.readModelsJson()).toEqual({ providers: {} });
  });

  it("an unparsable file reads as empty (one pi cannot read either)", () => {
    writeFileSync(modelsFile, "{ providers: this is not json");
    expect(mj.readModelsJson()).toEqual({ providers: {} });
  });
});
