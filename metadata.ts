/**
 * metadata.ts — per-server:model capability metadata (thinking style,
 * context size, sampling tuning), persisted to
 * ~/.pi/agent/llama-metadata.json so overrides survive model rebuilds.
 *
 *  • debounced store (load/save/prune/migrate/persist)
 *  • overlay application into Pi model configs (via thinking.ts)
 *    (thinking, context window, and the user's sampling tuning)
 *  • lazy /props discovery on the first response per model
 */
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import {
  resolveServers,
  resolveApiKey,
  API_KEY_PLACEHOLDER,
  PROPS_TIMEOUT_MS,
} from "./server";
import { classifyThinkingStyle } from "./thinking-style";
import {
  applyEnableThinkingSupport,
  applyEffortThinkingSupport,
} from "./thinking";
import { atomicWrite, agentDir } from "./ext-settings";
import { serverSamplingDefaults, type SamplingMap, type Tuning } from "./sampling";

function metadataJsonPath(): string {
  return join(agentDir(), "llama-metadata.json");
}

// ── Types ───────────────────────────────────────────────────────────────

export interface ModelMetadataEntry {
  thinking?: "effort" | "toggle";
  effortLevels?: string[];
  effortAliases?: Record<string, string>;
  effortOff?: boolean;
  /** Off-token in the template's effort vocabulary (none/off/no_think). */
  effortOffToken?: string;
  /**
   * Effort variable names the template actually reads (e.g. ["thinking_effort"]).
   * The /props caps cannot tell the names apart, so without this a
   * thinking_effort model would be sent the two standard names next session.
   */
  effortVarNames?: string[];
  contextWindow?: number;
  /**
   * Sampling the server applies when a request does not override it
   * (/props default_generation_settings.params). Display baseline only:
   * applyMetadataOverlay never writes it into a model config — the user's
   * tuning (below) and models.json modelOverrides are what override it, and
   * unset means "ask the server".
   */
  sampling?: SamplingMap;
  /**
   * The user's sampling tuning (/llama-sampling), baked into the model record
   * at build time by applyMetadataOverlay. A hand-written models.json
   * modelOverrides entry for the same key still wins — pi applies it after
   * the model entry (sampling.ts documents the chain).
   */
  tuning?: Tuning;
}

export interface ModelMetadata {
  [serverId: string]: { [modelId: string]: ModelMetadataEntry };
}

// ── Store (debounced writes) ────────────────────────────────────────────

let metadataWriteTimer: NodeJS.Timeout | null = null;
let pendingMetadataStr: string | null = null;
let overlayWriteError: string | null = null;

/** How long a tuned key sits in memory before it reaches disk. */
export const METADATA_DEBOUNCE_MS = 1000;

/** Why the overlay could not reach disk, or null while writes land. The caller
 *  that the user is waiting on reports it (the tuning path in index.ts); it is
 *  kept here so the failure is still findable after that toast is gone. */
export function getOverlayWriteError(): string | null {
  return overlayWriteError;
}

export function loadMetadataOverlay(): ModelMetadata {
  // A debounced write has not reached disk yet: read what is pending, or the
  // next persist would merge over a stale file and drop the first write — and
  // a provider build here would bake the previous overlay.
  if (pendingMetadataStr !== null) {
    try { return JSON.parse(pendingMetadataStr); } catch {}
  }
  const filePath = metadataJsonPath();
  if (existsSync(filePath)) {
    try { return JSON.parse(readFileSync(filePath, "utf-8")); } catch {}
  }
  return {};
}

/**
 * Land the pending overlay. **Never throws** — the usual caller is a timer
 * callback, and a throw escaping one is an uncaughtException, which pi answers
 * by exiting. On failure the pending content stays put: the session keeps the
 * values (loadMetadataOverlay reads pending first) and the next flush retries,
 * so an unwritable file costs a message and not the tuning just typed.
 */
function writeOverlayNow(): string | null {
  if (pendingMetadataStr === null) return null;
  try {
    atomicWrite(metadataJsonPath(), pendingMetadataStr);
  } catch (err) {
    overlayWriteError = err instanceof Error ? err.message : String(err);
    return overlayWriteError;
  }
  pendingMetadataStr = null;
  overlayWriteError = null;
  return null;
}

export function saveMetadataOverlay(metadata: ModelMetadata): void {
  if (metadataWriteTimer) clearTimeout(metadataWriteTimer);
  pendingMetadataStr = JSON.stringify(metadata, null, 2) + "\n";
  metadataWriteTimer = setTimeout(() => {
    metadataWriteTimer = null;
    writeOverlayNow();
  }, METADATA_DEBOUNCE_MS);
  metadataWriteTimer.unref?.(); // a pending write must not keep a quitting process alive
}

/**
 * Flush a pending debounced write (session shutdown, or before anything reads
 * the overlay back off disk). Answers with the write error, null once the
 * overlay is on disk.
 */
export function flushMetadataWrite(): string | null {
  if (metadataWriteTimer) { clearTimeout(metadataWriteTimer); metadataWriteTimer = null; }
  return writeOverlayNow();
}

/**
 * Prune metadata for removed/renamed models (only for reachable servers).
 */
export function cleanupStaleMetadata(overlay: ModelMetadata, validModels: Map<string, Set<string>>, reachableServers: string[]): void {
  let pruned = false;
  for (const serverId of Object.keys(overlay)) {
    // Skip servers that weren't reachable — don't delete their metadata
    if (!reachableServers.includes(serverId)) continue;

    const valid = validModels.get(serverId);
    if (!valid) {
      delete overlay[serverId];
      pruned = true;
      continue;
    }
    for (const modelId of Object.keys(overlay[serverId])) {
      if (!valid.has(modelId)) {
        delete overlay[serverId][modelId];
        pruned = true;
      }
    }
    if (Object.keys(overlay[serverId]).length === 0) {
      delete overlay[serverId];
      pruned = true;
    }
  }
  if (pruned) {
    saveMetadataOverlay(overlay);
  }
}

/**
 * Re-key persisted metadata entries from real server ids to the alias ids
 * used in models.json, so thinking/context overrides survive the id switch.
 * Existing alias-keyed entries win over stale real-id entries.
 */
export function migrateMetadataKeys(overlay: ModelMetadata, serverId: string, apiIds: Map<string, string>): boolean {
  const srv = overlay[serverId];
  if (!srv) return false;
  let changed = false;
  for (const [realId, apiId] of apiIds) {
    if (realId === apiId || !srv[realId]) continue;
    if (srv[apiId]) {
      delete srv[realId];
    } else {
      srv[apiId] = srv[realId];
      delete srv[realId];
    }
    changed = true;
  }
  return changed;
}

/** Everything describing one thinking classification, as one unit. */
const THINKING_FIELDS = [
  "thinking",
  "effortLevels",
  "effortAliases",
  "effortOff",
  "effortOffToken",
  "effortVarNames",
] as const;

function canonicalJson(val: unknown): string {
  if (val === null || typeof val !== "object") return JSON.stringify(val);
  if (Array.isArray(val)) return `[${val.map(canonicalJson).join(",")}]`;
  const obj = val as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJson(obj[k])}`).join(",")}}`;
}

/** Merge an entry for server:model into the persisted overlay. */
export function persistModelMetadata(serverId: string, modelId: string, data: ModelMetadataEntry): void {
  const overlay = loadMetadataOverlay();
  if (!overlay[serverId]) overlay[serverId] = {};
  const existing = overlay[serverId][modelId] || {};
  const base: Record<string, unknown> = { ...existing };
  // A thinking classification replaces the previous one wholesale: fields of an
  // old style (effort → toggle, or thinking → none) must not survive beside it.
  // Sibling keys — tuning, contextWindow, sampling — are never touched.
  if ("thinking" in data) {
    for (const field of THINKING_FIELDS) delete base[field];
  }
  // An explicit undefined clears the key (data.thinking = undefined means the
  // model no longer exposes thinking at all)
  for (const [k, v] of Object.entries(data)) {
    if (v === undefined) delete base[k];
    else base[k] = v;
  }
  const merged = base as ModelMetadataEntry;
  // /props answers the same way every session; re-persisting what is already
  // stored must not rewrite the file (key-order-independent)
  if (canonicalJson(merged) === canonicalJson(existing)) return;
  if (Object.keys(merged).length === 0) delete overlay[serverId][modelId];
  else overlay[serverId][modelId] = merged;
  if (Object.keys(overlay[serverId]).length === 0) delete overlay[serverId];
  saveMetadataOverlay(overlay);
}

// ── Overlay application ─────────────────────────────────────────────────

/**
 * Apply the persisted metadata entry for server:model to a Pi model config:
 * thinking style (via thinking.ts) + context window override.
 */
export function applyMetadataOverlay(model: Record<string, any>, serverId: string, overlay?: ModelMetadata): void {
  const data = overlay ?? loadMetadataOverlay();
  const entry = data[serverId]?.[model.id];
  if (!entry) return;
  if (entry.thinking) {
    switch (entry.thinking) {
      case "effort":
        applyEffortThinkingSupport(model, {
          levels: entry.effortLevels,
          aliases: entry.effortAliases,
          off: entry.effortOff === true,
          offToken: entry.effortOffToken,
          varNames: entry.effortVarNames,
        });
        break;
      case "toggle":
        // enable_thinking boolean toggle (Qwen, Gemma4, etc.)
        applyEnableThinkingSupport(model);
        break;
    }
  }
  if (entry.contextWindow) {
    model.contextWindow = entry.contextWindow;
    model.maxTokens = entry.contextWindow;
  }
  if (entry.tuning?.samplingParams) {
    model.samplingParams = entry.tuning.samplingParams;
  }
  if (entry.tuning?.samplingParamsByThinkingLevel) {
    model.samplingParamsByThinkingLevel = entry.tuning.samplingParamsByThinkingLevel;
  }
}

// ── Lazy /props Metadata Discovery ──────────────────────────────────────

// Track which server:model combos have been discovered to avoid duplicate queries
const discoveredMetadata = new Set<string>();
const pendingMetadata = new Set<string>();
const activeDiscoveries = new Set<AbortController>();
let discoveryGen = 0;

/** Drop discovery tracking and cancel in-flight /props probes (session shutdown). */
export function resetDiscoveryState(): void {
  discoveryGen++;
  discoveredMetadata.clear();
  pendingMetadata.clear();
  for (const ac of activeDiscoveries) ac.abort();
  activeDiscoveries.clear();
}

/** Pi-glue seams: notifications, status-bar updates, and the post-update
 *  lazy re-sync — all injected by index.ts. */
export interface DiscoveryHooks {
  notify?: (message: string, type: "info" | "warning" | "error") => void;
  onStatus?: (status: string | undefined) => void;
  onUpdated?: () => void;
}

export async function discoverModelMetadata(
  serverId: string,
  modelId: string,
  hooks?: DiscoveryHooks,
): Promise<void> {
  const servers = resolveServers();
  const server = servers.find((s) => s.id === serverId);
  if (!server) return;

  const key = `${serverId}:${modelId}`;
  if (discoveredMetadata.has(key)) return;
  if (pendingMetadata.has(key)) return;

  pendingMetadata.add(key);
  const myGen = discoveryGen;
  const controller = new AbortController();
  activeDiscoveries.add(controller);
  const timer = setTimeout(() => controller.abort(), PROPS_TIMEOUT_MS);
  timer.unref?.();
  const propsUrl = `${server.url.replace(/\/+$/, "")}/props?model=${encodeURIComponent(modelId)}&autoload=false`;

  try {
    const response = await fetch(propsUrl, {
      signal: controller.signal,
      headers: {
        ...(resolveApiKey(serverId) !== API_KEY_PLACEHOLDER ? { Authorization: `Bearer ${resolveApiKey(serverId)}` } : {}),
      },
    });
    if (myGen !== discoveryGen) return;

    if (!response.ok) {
      discoveredMetadata.add(key); // don't retry + notify on every response
      hooks?.notify?.(`[llama-link] /props for ${modelId} returned ${response.status}`, "error");
      return;
    }

    const data = await response.json();
    if (myGen !== discoveryGen) return;
    let updated = false;
    const metadata: ModelMetadataEntry = {};

    // Effort styles (reasoning_effort/reasoning_strength) are classified first:
    // templates like Qwen3.8 have both enable_thinking and a tiered effort var.
    const style = classifyThinkingStyle(data);
    if (style.style !== "none") {
      metadata.thinking = style.style;
      if (style.style === "effort" && style.effort) {
        if (style.effort.levels) metadata.effortLevels = style.effort.levels;
        if (style.effort.aliases) metadata.effortAliases = style.effort.aliases;
        metadata.effortOff = style.effort.off;
        if (style.effort.offToken) metadata.effortOffToken = style.effort.offToken;
        if (style.effort.varNames) metadata.effortVarNames = style.effort.varNames;
      }
      updated = true;
    } else if (loadMetadataOverlay()[serverId]?.[modelId]?.thinking) {
      // A model replaced under this id lost its thinking template: clear the
      // stale classification instead of keeping levels the model cannot take
      metadata.thinking = undefined;
      updated = true;
    }

    if (data?.default_generation_settings?.n_ctx) {
      metadata.contextWindow = data.default_generation_settings.n_ctx;
      updated = true;
    }

    // Server-side sampling defaults: persisted so the sampling UI can name the
    // baseline without another API call. Not a model-config override, so it does
    // not by itself justify re-syncing models.json
    const serverSampling = serverSamplingDefaults(data);
    if (serverSampling) metadata.sampling = serverSampling;

    if (Object.keys(metadata).length > 0) {
      persistModelMetadata(serverId, modelId, metadata);
    }

    discoveredMetadata.add(key);

    if (!updated) return;

    // Flush before the re-sync: the refresh rebuilds the catalog from disk, so
    // the discovered overlay has to be there when it reads
    flushMetadataWrite();

    // Lazy re-sync to apply the overlay to the native provider without blocking
    hooks?.onUpdated?.();
  } catch (error) {
    if (myGen !== discoveryGen) return; // cancelled by session reset/shutdown
    const err = error as Error;
    const msg = err.name === "AbortError" ? "timeout" : err.message;
    discoveredMetadata.add(key); // don't retry + notify on every response
    hooks?.onStatus?.(undefined);
    hooks?.notify?.(`[llama-link] /props for ${modelId} failed: ${msg}`, "error");
  } finally {
    clearTimeout(timer);
    activeDiscoveries.delete(controller);
    pendingMetadata.delete(key);
  }
}
