/**
 * sampling.ts — the user-owned sampling layer for llama providers.
 *
 * The tuning lives in llama-metadata.json (`entry.tuning`); the native
 * provider bakes it into each model record at build time (buildModels →
 * applyMetadataOverlay), and pi's request path applies it as with any model
 * sampling config:
 *  • flat `samplingParams` applies to every thinking level
 *  • a level entry wins over the flat value for that level
 *  • pi forwards the merged map into the request body verbatim
 *    (openai-completions.ts `Object.assign(params, samplingParams)`)
 *
 * A hand-written models.json `modelOverrides[<modelId>].samplingParams*`
 * (pi's escape hatch) composes over the dynamic catalog and wins over the
 * baked tuning — pi applies modelOverrides last (provider-composer.ts
 * applyModelOverride), after the model entry. That is pi's composition, not
 * request-path code here; the UI (composeOverride, keyProvenance) shows the
 * same composed view and says when a tuning is shadowed.
 *
 * pi resolves the level entry AFTER clamping the requested level to one the
 * model exposes (packages/ai/src/models.ts clampThinkingLevel), so an entry for
 * an unexposed level is dead config that silently never applies —
 * exposedLevels() is what the UI offers.
 *
 * Backend acceptance (per-request, both verified in source):
 *  • llama-server: temperature / top_p / top_k / min_p
 *    (llama.cpp tools/server/server-task.cpp); unset = the server's own startup
 *    values (temp 0.80 top_p 0.95 top_k 40 min_p 0.05 in common/common.h)
 *  • Strata: the same keys (serve/server.py sampling_keys); unset temperature
 *    means greedy, and top_k is an integer clamped to 1..64 by the engine
 */
import { getSupportedThinkingLevels } from "@earendil-works/pi-ai";

export const SAMPLING_KEYS = ["temperature", "top_p", "top_k", "min_p"] as const;
export type SamplingKey = (typeof SAMPLING_KEYS)[number];

/** pi's own thinking levels (models.ts EXTENDED_THINKING_LEVELS). */
export const LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;
export type Level = (typeof LEVELS)[number];

/** "all" writes flat samplingParams (applies to every level). */
export type SamplingTarget = "all" | Level;

export type SamplingMap = Record<string, number>;

/** Sampling tuning as stored in either layer (flat + per-level maps). */
export interface Tuning {
  samplingParams?: SamplingMap;
  samplingParamsByThinkingLevel?: Record<string, SamplingMap>;
}

/** The models.json modelOverrides layer (a hand-written escape hatch). */
export type SamplingOverride = Tuning;

/**
 * Sampling defaults the server reports for this model (/props).
 * llama-server holds params as float32, and /props prints the full float64
 * expansion (0.95f → 0.949999988079071) — round to the intended decimal.
 */
export function serverSamplingDefaults(props: any): SamplingMap | undefined {
  const params = props?.default_generation_settings?.params;
  if (!params || typeof params !== "object") return undefined;
  const out: SamplingMap = {};
  for (const key of SAMPLING_KEYS) {
    const v = params[key];
    if (typeof v === "number" && Number.isFinite(v)) out[key] = Math.round(v * 1e4) / 1e4;
  }
  return Object.keys(out).length ? out : undefined;
}

/** Validate one tuned value. Returns the number, or an error message. */
export function parseSamplingValue(key: SamplingKey, raw: string): { value?: number; error?: string } {
  const text = raw.trim();
  const value = Number(text);
  if (!text || !Number.isFinite(value)) return { error: `${key}: expected a number, got "${raw.trim()}"` };
  switch (key) {
    case "temperature":
      if (value < 0) return { error: "temperature must be >= 0 (0 = greedy)" };
      break;
    case "top_p":
      if (value <= 0 || value > 1) return { error: "top_p must be > 0 and <= 1 (1 = no truncation)" };
      break;
    case "top_k":
      if (!Number.isInteger(value) || value < 0) {
        return { error: "top_k must be a whole number >= 0 (0 = full vocab; a Strata server clamps to 1..64)" };
      }
      break;
    case "min_p":
      if (value < 0 || value > 1) return { error: "min_p must be 0..1 (0 = off)" };
      break;
  }
  return { value };
}

/** Levels pi can actually use for this model config (mirrors getSupportedThinkingLevels). */
export function exposedLevels(model: Record<string, any>): Level[] {
  return getSupportedThinkingLevels(model as any) as Level[];
}

/**
 * The level that actually runs for this model, and where it comes from.
 * pi's own priority: per-model default > global default > current session
 * level (agent-session.ts _getThinkingLevelForModelSwitch); then pi clamps to
 * the model's exposed levels.
 */
export function effectiveLevel(
  model: Record<string, any>,
  providerId: string,
  modelId: string,
  settings: any,
  currentLevel: string,
): { level: Level; source: string; clampedFrom?: string } {
  const perModel = settings?.modelThinkingLevels?.[`${providerId}/${modelId}`];
  const global = settings?.defaultThinkingLevel;
  const raw = perModel ?? global ?? currentLevel;
  const source = perModel ? "per-model default" : global ? "global default" : "current session";
  const supported = exposedLevels(model);
  const level = (supported.includes(raw as Level) ? raw : clampLevel(raw as Level, supported)) as Level;
  return { level, source, clampedFrom: level !== raw ? raw : undefined };
}

/** Same climb-then-descend search pi uses (models.ts clampThinkingLevel). */
export function clampLevel(level: Level, supported: Level[]): Level {
  if (supported.includes(level)) return level;
  const idx = LEVELS.indexOf(level);
  if (idx === -1) return supported[0] ?? "off";
  for (let i = idx; i < LEVELS.length; i++) if (supported.includes(LEVELS[i] as Level)) return LEVELS[i] as Level;
  for (let i = idx - 1; i >= 0; i--) if (supported.includes(LEVELS[i] as Level)) return LEVELS[i] as Level;
  return supported[0] ?? "off";
}

export function readOverride(
  config: any,
  providerId: string,
  modelId: string,
): SamplingOverride | undefined {
  const entry = config?.providers?.[providerId]?.modelOverrides?.[modelId];
  if (!entry) return undefined;
  return { samplingParams: entry.samplingParams, samplingParamsByThinkingLevel: entry.samplingParamsByThinkingLevel };
}

/**
 * The sampling config the request will actually see: the baked tuning with
 * the hand-written modelOverrides layer merged on top (per level as well as
 * flat). pi composes the model entry (tuning baked in) first and applies
 * modelOverrides last, so anything the UI shows or compares has to be this
 * view. Empty containers are pruned.
 */
export function composeOverride(override: SamplingOverride | undefined, tuning: Tuning | undefined): Tuning {
  const out: Tuning = {};
  const flat = { ...(tuning?.samplingParams || {}), ...(override?.samplingParams || {}) };
  if (Object.keys(flat).length) out.samplingParams = flat;
  const levels: Record<string, SamplingMap> = {};
  for (const level of [...new Set([
    ...Object.keys(tuning?.samplingParamsByThinkingLevel || {}),
    ...Object.keys(override?.samplingParamsByThinkingLevel || {}),
  ])]) {
    const map = {
      ...(tuning?.samplingParamsByThinkingLevel?.[level] || {}),
      ...(override?.samplingParamsByThinkingLevel?.[level] || {}),
    };
    if (Object.keys(map).length) levels[level] = map;
  }
  if (Object.keys(levels).length) out.samplingParamsByThinkingLevel = levels;
  return out;
}

/** Where the value a level actually uses comes from (highest layer first). */
export type Provenance = "override" | "override-global" | "level" | "global" | "server" | "unset";

/** The value comes from a hand-written models.json modelOverrides entry. */
export function isOverride(source: Provenance): boolean {
  return source === "override" || source === "override-global";
}

export function keyProvenance(
  override: SamplingOverride | undefined,
  tuning: Tuning | undefined,
  serverDefaults: SamplingMap | undefined,
  target: SamplingTarget,
  key: SamplingKey,
): { source: Provenance; value?: number } {
  if (target !== "all") {
    const own = override?.samplingParamsByThinkingLevel?.[target]?.[key];
    if (own !== undefined) return { source: "override", value: own };
  }
  const oGlobal = override?.samplingParams?.[key];
  if (oGlobal !== undefined) return { source: "override-global", value: oGlobal };
  if (target !== "all") {
    const own = tuning?.samplingParamsByThinkingLevel?.[target]?.[key];
    if (own !== undefined) return { source: "level", value: own };
  }
  const tGlobal = tuning?.samplingParams?.[key];
  if (tGlobal !== undefined) return { source: "global", value: tGlobal };
  const server = serverDefaults?.[key];
  if (server !== undefined) return { source: "server", value: server };
  return { source: "unset" };
}

/**
 * Key-select item: the value plus the layer it comes from. A level that inherits
 * says so instead of repeating a number it does not own.
 */
export function formatKeyItem(target: SamplingTarget, key: SamplingKey, prov: { source: Provenance; value?: number }): string {
  switch (prov.source) {
    case "override": return `${key} = ${num(prov.value!)} (override, this level)`;
    case "override-global": return `${key} = ${num(prov.value!)} (override, all levels)`;
    case "level": return `${key} = ${num(prov.value!)} (this level)`;
    case "global": return target === "all"
      ? `${key} = ${num(prov.value!)} (global)`
      : `${key} = ${num(prov.value!)} (same as global)`;
    case "server": return `${key} = ${num(prov.value!)} (server)`;
    default: return `${key} — unset`;
  }
}

/**
 * Level-select item: what this target contributes, never the merged result —
 * a level with nothing of its own is the default and says "same as global".
 */
export function formatTargetItem(target: SamplingTarget, override: SamplingOverride | undefined): string {
  if (target === "all") {
    const s = formatSampling(override?.samplingParams || {});
    return s ? `all levels (global) — set: ${s}` : "all levels (global) — nothing set";
  }
  const s = formatSampling(override?.samplingParamsByThinkingLevel?.[target] || {});
  return s ? `${target} — own: ${s}` : `${target} — same as global`;
}

/** Values in effect for one level: server defaults, then flat, then the level entry. */
export function effectiveSampling(
  override: SamplingOverride | undefined,
  tuning: Tuning | undefined,
  serverDefaults: SamplingMap | undefined,
  level: Level,
): SamplingMap {
  const composed = composeOverride(override, tuning);
  return {
    ...(serverDefaults || {}),
    ...(composed.samplingParams || {}),
    ...(composed.samplingParamsByThinkingLevel?.[level] || {}),
  };
}

/**
 * Set (or clear, when value === undefined) one key for one target inside a
 * metadata model entry's `tuning`. Mutates the entry in place — the caller
 * owns the overlay copy and persists it; returns whether anything changed
 * (a call that changes nothing has to say so, the caller decides when to
 * write). Empty containers are pruned so the file never keeps dead keys;
 * sibling keys (thinking, contextWindow, the sampling display baseline) are
 * never touched.
 */
export function setSampling(
  entry: any,
  target: SamplingTarget,
  key: SamplingKey,
  value: number | undefined,
): boolean {
  const before = JSON.stringify(entry.tuning ?? null);
  if (target === "all") {
    const tuning = entry.tuning || (entry.tuning = {});
    const map = tuning.samplingParams || (tuning.samplingParams = {});
    if (value === undefined) delete map[key];
    else map[key] = value;
    if (!Object.keys(map).length) delete tuning.samplingParams;
  } else {
    const tuning = entry.tuning || (entry.tuning = {});
    const levels = tuning.samplingParamsByThinkingLevel || (tuning.samplingParamsByThinkingLevel = {});
    const map = levels[target] || (levels[target] = {});
    if (value === undefined) delete map[key];
    else map[key] = value;
    if (!Object.keys(map).length) delete levels[target];
    if (!Object.keys(levels).length) delete tuning.samplingParamsByThinkingLevel;
  }
  // A tuning with nothing left is noise in the file; the entry itself may
  // still carry other keys, and those are never touched
  if (entry.tuning && !entry.tuning.samplingParams && !entry.tuning.samplingParamsByThinkingLevel) {
    delete entry.tuning;
  }
  return JSON.stringify(entry.tuning ?? null) !== before;
}

export function carriesSampling(entry: any): boolean {
  return Boolean(entry?.samplingParams || entry?.samplingParamsByThinkingLevel);
}

/** `temp 0.80 · top_p 0.95 · top_k 40` — llama-link's compact style. */
export function formatSampling(map: SamplingMap): string {
  const parts = SAMPLING_KEYS.filter((k) => map[k] !== undefined).map((k) => `${shortKey(k)} ${num(map[k])}`);
  return parts.join(" · ");
}

export function shortKey(key: SamplingKey): string {
  return key === "temperature" ? "temp" : key;
}

export function num(v: number): string {
  return Number.isInteger(v) ? String(v) : v.toFixed(2);
}

/**
 * Note for when the running level is not what a settings value naively says.
 * pi runs requests at the live session level (clamped to the model's exposed
 * levels) and only applies per-model/global defaults when the model is
 * (re)selected, so the two can diverge:
 *  • live ≠ on-switch → `model default X` / `default X` — the stored level
 *    pi would apply on the next (re)selection
 *  • running level is a clamped settings value → `← X`
 */
export function switchNote(
  live: Level,
  onSwitch: Level,
  source?: string,
  clampedFrom?: string,
): string | undefined {
  if (live !== onSwitch) {
    const name = source === "per-model default" ? "model default" : "default";
    return `${name} ${onSwitch}`;
  }
  return clampedFrom ? `← ${clampedFrom}` : undefined;
}

/**
 * Sampling line for the /llama-model overlay: the values the request actually
 * carries (resolved at the live level) plus a note when the level that a
 * (re)selection would run at differs (see switchNote).
 */
export function samplingStatusLine(
  effective: Tuning,
  serverDefaults: SamplingMap | undefined,
  level: Level,
  note?: string,
): string {
  const label = note ? `${level}${note.startsWith("←") ? " " : " · "}${note}` : level;
  const inEffect = {
    ...(serverDefaults || {}),
    ...(effective.samplingParams || {}),
    ...(effective.samplingParamsByThinkingLevel?.[level] || {}),
  };
  const s = formatSampling(inEffect);
  if (!s) return `Sampling [${label}]: server values unknown (the model has not answered /props yet)`;
  const tuned = carriesSampling(effective) ? "" : " (server defaults)";
  return `Sampling [${label}]: ${s}${tuned}`;
}
