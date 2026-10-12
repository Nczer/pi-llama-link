/**
 * sync.ts — models.json: the one-time legacy migration plus the reader /
 * writer used by the /llama-sampling editor (modelOverrides is the only
 * llama-owned models.json content left).
 *
 * Model catalogs no longer live in models.json — the native provider
 * (provider.ts) owns them in memory, persisted by pi to models-store.json.
 */
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { PROVIDER_IDS } from "./server";
import { atomicWrite, agentDir } from "./ext-settings";

const MODELS_JSON = join(agentDir(), "models.json");

export interface ModelsJson {
  providers: Record<string, any>;
}

let modelsJsonParseFailed = false;

function loadModelsJson(): ModelsJson {
  modelsJsonParseFailed = false;
  if (existsSync(MODELS_JSON)) {
    try {
      return JSON.parse(stripJsonComments(stripBom(readFileSync(MODELS_JSON, "utf-8"))));
    } catch {
      // An existing file we cannot read must never be treated as empty: the
      // sync would then write a file holding only the llama providers
      modelsJsonParseFailed = true;
    }
  }
  return { providers: {} };
}

/**
 * true when the last models.json read hit an existing but unparsable file.
 * Writers refuse to touch the file in that state.
 */
export function modelsJsonUnreadable(): boolean {
  return modelsJsonParseFailed;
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

export function readModelsJson(): ModelsJson {
  return loadModelsJson();
}

/**
 * Read-modify-write models.json (the /llama-sampling editor's modelOverrides
 * path). The file is only touched when `mutate` reports a change; an
 * existing but unparsable file is refused.
 */
export function patchModelsJson(mutate: (config: ModelsJson) => boolean): boolean {
  const config = loadModelsJson();
  if (modelsJsonParseFailed) return false;
  if (!mutate(config)) return false;
  atomicWrite(MODELS_JSON, JSON.stringify(config, null, 2) + "\n");
  return true;
}

/**
 * One-time migration to native providers: remove the llama.cpp provider
 * blocks that llama-link used to sync into models.json. Leftover models[]
 * entries would shadow the live catalog (pi composes models.json over the
 * dynamic catalog by model id), so the key must go.
 *
 * User-owned provider keys (modelOverrides, headers, compat, name) are kept:
 * the block is slimmed to those, otherwise deleted. An existing but
 * unparsable file is left untouched. Idempotent. Returns one human-readable
 * note per change, for logging at load.
 */
export function migrateLegacyModelsJson(): string[] {
  const notes: string[] = [];
  if (!existsSync(MODELS_JSON)) return notes;
  const config = loadModelsJson();
  if (
    modelsJsonParseFailed ||
    !config ||
    typeof config !== "object" ||
    !config.providers
  ) {
    return [
      "models.json could not be parsed — left untouched; remove the llama provider block manually",
    ];
  }
  let wrote = false;
  for (const id of PROVIDER_IDS) {
    const providerCfg = config.providers[id];
    if (!providerCfg || typeof providerCfg !== "object") continue;
    const userOwned = Object.keys(providerCfg).filter(
      (k) => !["models", "apiKey", "baseUrl", "api"].includes(k),
    );
    if (userOwned.length > 0) {
      config.providers[id] = Object.fromEntries(
        Object.entries(providerCfg).filter(([k]) => userOwned.includes(k)),
      );
      notes.push(
        `${id}: dropped the synced models[]/credentials, kept user keys (${userOwned.join(", ")})`,
      );
    } else {
      delete config.providers[id];
      notes.push(`${id}: removed the legacy provider block`);
    }
    wrote = true;
  }
  if (wrote) atomicWrite(MODELS_JSON, JSON.stringify(config, null, 2) + "\n");
  return notes;
}
