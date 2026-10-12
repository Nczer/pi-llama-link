/**
 * models-json.ts — a read-only view of ~/.pi/agent/models.json (pi's file).
 *
 * llama-link never writes models.json. Model catalogs live in the native
 * provider (provider.ts, persisted by pi to models-store.json) and sampling
 * tuning lives in llama-metadata.json (entry.tuning). models.json is read for
 * one thing only: the hand-written modelOverrides layer (pi's escape hatch —
 * pi composes it over the dynamic catalog and it wins over the baked tuning;
 * sampling.ts shows the composed view).
 */
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { agentDir } from "./ext-settings";

export const MODELS_JSON = join(agentDir(), "models.json");

export interface ModelsJson {
  providers: Record<string, any>;
}

/**
 * pi tolerates // comments and trailing commas in models.json
 * (coding-agent src/utils/json.ts stripJsonComments + stripBom); the same
 * tolerance is needed here or a commented file reads as empty.
 */
function stripJsonComments(text: string): string {
  return text
    .replace(/"(?:\\.|[^"\\])*"|\/\/[^\n]*/g, (m) => (m[0] === '"' ? m : ""))
    .replace(/"(?:\\.|[^"\\])*"|,(\s*[}\]])/g, (m, tail) => tail ?? (m[0] === '"' ? m : ""));
}

function stripBom(text: string): string {
  return text.replace(/^\uFEFF/, "");
}

/**
 * Tolerant read (comments/BOM/trailing commas, the way pi reads the file).
 * A missing or unparsable file reads as empty — the file is used for display
 * only, and an unparsable one is one pi cannot read either.
 */
export function readModelsJson(): ModelsJson {
  if (existsSync(MODELS_JSON)) {
    try {
      return JSON.parse(stripJsonComments(stripBom(readFileSync(MODELS_JSON, "utf-8"))));
    } catch {}
  }
  return { providers: {} };
}
