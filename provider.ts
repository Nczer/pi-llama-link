/**
 * provider.ts — the pure model builder: turn one server's live model list
 * into pi model-config records.
 *
 * No I/O — the metadata overlay and the previous catalog (models.json today,
 * pi's stored catalog later) are passed in, so the builder is fixture-
 * testable and reusable by both the models.json sync and the native provider.
 */
import {
  isAutoExposedCacheEntry,
  resolveContextSize,
  type ModelsDataProperty,
} from "./server";
import { applyMetadataOverlay, type ModelMetadata } from "./metadata";
import { carrySamplingFields } from "./sampling";

/**
 * Map each server model's real id to the id used by pi:
 * the first alias when present and not claimed by another model,
 * otherwise the real id. llama.cpp resolves aliases on all endpoints
 * (chat completions, /props, /slots, /models/load|unload), and pi
 * displays and requests by id — so an alias id shows the short name
 * and is directly usable as the request model.
 */
export function resolveApiIds(models: ModelsDataProperty[]): Map<string, string> {
  const taken = new Set(models.map((m) => m.id)); // real ids are always reserved
  const result = new Map<string, string>();
  for (const m of models) {
    const alias = m.aliases?.[0];
    const apiId = alias && !taken.has(alias) ? alias : m.id;
    if (apiId !== m.id) taken.add(apiId);
    result.set(m.id, apiId);
  }
  return result;
}

/** One built model-config record (what a models.json model entry holds). */
export interface BuiltModel {
  id: string;
  input: string[];
  contextWindow?: number;
  maxTokens?: number;
  reasoning: boolean;
  cost: { input: number; output: number; cacheRead: number; cacheWrite: number };
  // Capability overlay (thinking levels, compat) and carried sampling
  // fields land here.
  [key: string]: any;
}

/**
 * Build the model-config records for one server's live model list.
 * `models` must already be filtered (auto-exposed HF cache entries dropped)
 * and `apiIds` computed over that filtered list (see resolveApiIds).
 *
 * • context size: server-reported, else the value recorded in `previous`
 *   (an earlier read that reported one) — unknown stays unknown (field
 *   omitted, pi applies its own default)
 * • the capability overlay (thinking style, context override) is applied per
 *   model, keyed by the pi id — re-key the overlay with migrateMetadataKeys
 *   before calling when alias ids may have changed
 * • sampling fields are carried from `previous` so a rebuild never drops
 *   hand-written tuning
 */
export function buildModels(
  serverId: string,
  models: ModelsDataProperty[],
  apiIds: Map<string, string>,
  overlay: ModelMetadata,
  previous: Array<Record<string, any>>,
): BuiltModel[] {
  const prevById = new Map(previous.map((m) => [m.id, m] as const));
  return models.map((m) => {
    const id = apiIds.get(m.id)!;
    // An unreported context size stays unknown: keep what `previous` already
    // records rather than invent a number, and omit the field when nothing is
    // known — pi then applies its own default.
    const reported = resolveContextSize(m);
    const contextWindow = reported ?? prevById.get(id)?.contextWindow;
    const entry: BuiltModel = {
      id,
      input: (m.architecture?.input_modalities || ["text"]).filter(
        (mod) => mod === "text" || mod === "image",
      ),
      reasoning: false,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    };
    if (contextWindow !== undefined) {
      entry.contextWindow = contextWindow;
      entry.maxTokens = contextWindow;
    }
    applyMetadataOverlay(entry, serverId, overlay);
    carrySamplingFields(prevById.get(id), entry);
    return entry;
  });
}

/** Drop auto-exposed HF cache entries (undefined models) from a live list. */
export function filterExposed(models: ModelsDataProperty[]): ModelsDataProperty[] {
  return models.filter((m) => !isAutoExposedCacheEntry(m));
}
