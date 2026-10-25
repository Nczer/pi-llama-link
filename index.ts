import type {
  ExtensionAPI,
  ExtensionCommandContext,
  ExtensionContext,
  ProviderModelConfig,
} from "@earendil-works/pi-coding-agent";
import { thinkingBudgetFor } from "./thinking";
import { showStatus, showVersions, formatBuild, kindLabel, type BuildRow, STATUS_STATE } from "./status";
import {
  startInflightWatch,
  stopInflightWatch,
  formatLoadingProgress,
  type WatchGlue,
} from "./watch";
import {
  startPrefillWatch,
  onPrefillChunk,
  settlePrefill,
  stopPrefillWatch,
  type PrefillGlue,
} from "./prefill";
import {
  discoverModelMetadata,
  flushMetadataWrite,
  resetDiscoveryState,
  loadMetadataOverlay,
  saveMetadataOverlay,
} from "./metadata";
import { readModelsJson } from "./models-json";
import {
  createLlamaLinkProvider,
  clearCatalogStash,
  filterExposed,
  resolveApiIds,
  stashCatalogs,
} from "./provider";
import {
  SAMPLING_KEYS,
  exposedLevels,
  clampLevel,
  effectiveLevel,
  switchNote,
  composeOverride,
  readOverride,
  keyProvenance,
  isOverride,
  formatKeyItem,
  formatTargetItem,
  setSampling,
  parseSamplingValue,
  formatSampling,
  samplingStatusLine,
  num,
  type SamplingKey,
  type SamplingTarget,
  type Level,
} from "./sampling";
import {
  EXT_LABEL,
  PROVIDER_IDS,
  rpc,
  clearCaches,
  detectMode,
  resolveServers,
  gatherServers,
  loadModelAndWait,
  unloadModelOnServer,
  detectServer,
  fetchBuild,
  parseVramArg,
  fetchVram,
  readVram,
  vramChoices,
  pickVramTarget,
  setVramReserve,
  formatVram,
  ModelInspector,
  matchModel,
  isAutoExposedCacheEntry,
  type ServerInfo,
  type ServerMode,
  type ServerConfig,
  type ModelsResponse,
  type ModelsDataProperty,
  type LoadProgressState,
} from "./server";

// ── Thinking Template Support ─────────────────────────────────────────
// Style classification over /props data: thinking-style.ts.
// Config + payload application: thinking.ts.

// ── Config Resolution ─────────────────────────────────────────────────
// Settings loading, server resolution, per-server auth: server.ts.
// Metadata store + lazy /props discovery: metadata.ts.
// models.json reader (hand-written modelOverrides display): models-json.ts.

// Dedup for the "llama" status-bar slot. Watcher polls fire faster than
// the displayed string changes, so redundant setStatus calls (and the
// TUI re-renders they trigger) are skipped.
let lastLlamaStatus: string | undefined;
function setLlamaStatus(ctx: ExtensionContext, value: string | undefined): void {
  if (value === lastLlamaStatus) return;
  lastLlamaStatus = value;
  try { ctx.ui.setStatus("llama", value); } catch { /* stale context */ }
}

// Status for a load this extension started (/llama-load): server.ts reports raw
// state, watch.ts formats it, so the command's line matches the auto-load
// watcher's (same words, same theme). Non-loading / no state clears the slot.
function setLoadProgress(ctx: ExtensionContext, state: LoadProgressState | undefined): void {
  let theme;
  try { theme = ctx.ui.theme; } catch { return; }
  if (!theme) return;
  setLlamaStatus(ctx, state && state.status === "loading" ? formatLoadingProgress(state, theme) : undefined);
}

// ── Native provider registration ────────────────────────────────────────

// Registered providers and the URL each was registered under — per extension
// instance, not per module. pi creates a fresh ModelRuntime and re-runs the
// extension factory at every session replacement (/nn, /resume, fork, /reload),
// while jiti caches the module across sessions: module-level bookkeeping would
// still report the previous runtime's registrations and leave the new runtime
// with no llama provider, so the session's model cannot resolve.
// Session start re-runs the reconcile within one instance, so a server added,
// removed, or moved in settings needs no /reload.

function reconcileProviders(pi: ExtensionAPI, registeredProviders: Map<string, string>): void {
  const live = resolveServers();
  for (const server of live) {
    const baseUrl = server.url + "/v1";
    if (registeredProviders.get(server.id) !== baseUrl) {
      pi.registerProvider(createLlamaLinkProvider(server));
      registeredProviders.set(server.id, baseUrl);
    }
  }
  for (const id of [...registeredProviders.keys()]) {
    if (!live.some((s) => s.id === id)) {
      pi.unregisterProvider(id);
      registeredProviders.delete(id);
    }
  }
}

// ── Switching Pi's current model to a server model ─────────────────

/**
 * Point Pi's current model at a model on this server (no-op when it is
 * already current). The native provider's catalog is refreshed first —
 * consuming a stashed /models fetch when one is fresh, else fetching — and
 * the model is selected from the registry: no /reload needed. `allModels`
 * is the server's full live list, which the alias resolution must run over
 * (an alias is only the pi id when unclaimed by a sibling model). Returns
 * false when the switch did not happen.
 */
async function switchPiModel(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  server: ServerConfig,
  m: { id: string; aliases?: string[] },
  allModels: ModelsDataProperty[],
): Promise<boolean> {
  const current = ctx.model;
  if (current && (current as any).provider === server.id && matchModel(m, current.id)) {
    return true;
  }

  const apiId = resolveApiIds(filterExposed(allModels)).get(m.id);
  if (!apiId) {
    ctx.ui.notify(`${m.aliases?.[0] || m.id} not in the server's model list`, "error");
    return false;
  }
  await ctx.modelRegistry.refresh({ providers: [server.id] }).catch(() => {});
  const model = ctx.modelRegistry.find(server.id, apiId);
  if (!model) {
    ctx.ui.notify(`${apiId} is not in the model registry — is ${server.name} reachable?`, "error");
    return false;
  }
  const ok = await pi.setModel(model);
  if (!ok) {
    ctx.ui.notify(`Could not switch: no API key configured for ${server.id}`, "error");
    return false;
  }
  ctx.ui.notify(`Current model → ${apiId}`, "info");
  return true;
}

/**
 * Resolve a server-side model entry by id or alias (fresh /models fetch)
 * and switch Pi's current model to it. Used for the /llama-load auto-switch.
 */
async function switchToLoaded(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  server: ServerConfig,
  idOrAlias: string,
): Promise<void> {
  const res = await rpc<ModelsResponse>(server, "/models").catch(() => undefined);
  const models = res?.data || [];
  const entry = models.find((m) => matchModel(m, idOrAlias));
  // A failed fetch leaves models empty, so no entry: one notice covers both.
  // Reserving the guard here is also what narrows res for detectMode below.
  if (!entry || !res) {
    ctx.ui.notify(`${idOrAlias} not found on ${server.name} — current model unchanged`, "warning");
    return;
  }
  // Stash the fetch: the switch's registry refresh consumes it (one fetch)
  stashCatalogs([{ server, ready: true, models, mode: detectMode(res) }]);
  await switchPiModel(pi, ctx, server, entry, models);
}

// ── Unload Command ────────────────────────────────────────────────────

/**
 * Pick the first loaded model that is safe to unload: it has at least one
 * readable slot and none of them has an in-flight generation.
 * A model whose slots can't be read (empty response, e.g. request failed)
 * is skipped — better to refuse than to interrupt a generation we can't see.
 */
async function pickIdleLoadedModel(
  inspector: ModelInspector,
  loaded: Array<{ id: string; name: string; aliases?: string[]; status: string }>,
  mode: ServerMode,
): Promise<{ id: string; name: string; aliases?: string[]; status: string } | undefined> {
  for (const m of loaded) {
    const slots = await inspector.getSlots(mode === "router" ? m.id : undefined);
    if (slots.length === 0) continue; // unverifiable — skip
    if (slots.some((s) => s.is_processing)) continue; // in use
    return m;
  }
  return undefined;
}

async function unloadModel(ctx: ExtensionCommandContext): Promise<void> {
  const current = ctx.model;

  const modelProvider = (current as any)?.provider;
  if (!current || !PROVIDER_IDS.includes(modelProvider)) {
    ctx.ui.notify(`Current model is not a ${EXT_LABEL} model (provider: ${modelProvider || "none"})`, "error");
    return;
  }

  const servers = resolveServers();
  const server = servers.find((s) => s.id === modelProvider);

  if (!server) {
    ctx.ui.notify(`No server found for provider ${modelProvider}`, "error");
    return;
  }

  let modelsRes: ModelsResponse;
  try {
    modelsRes = await rpc<ModelsResponse>(server, "/models");
  } catch {
    ctx.ui.notify(`${server.name} unreachable`, "error");
    return;
  }
  const mode = detectMode(modelsRes);
  const inspector = new ModelInspector(server, { data: modelsRes.data || [], mode });
  const loadedModels = await inspector.loadedModels();
  // Prefer the current Pi model (explicit intent); otherwise fall back to the
  // first loaded model with no in-flight generation, never to a busy one
  // (current.id may be an alias, loaded models carry real ids + aliases)
  const serverModel =
    loadedModels.find((m) => matchModel(m, current.id)) ||
    (await pickIdleLoadedModel(inspector, loadedModels, mode));

  if (!serverModel) {
    ctx.ui.notify(
      loadedModels.length
        ? `${server.name}: no loaded model is idle (${loadedModels.length} loaded, all in use or unreadable) — nothing unloaded`
        : `${server.name}: no model loaded`,
      "info",
    );
    return;
  }

  const modelId = mode === "router" ? serverModel.id : current.id;
  try {
    await unloadModelOnServer(server, modelId);
    ctx.ui.notify(`Unloaded ${serverModel.name} from ${server.name}`, "info");
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg.includes("HTTP 409")) {
      ctx.ui.notify(`${server.name}: the model is busy — try again once the current request finishes`, "info");
    } else {
      ctx.ui.notify(`Failed to unload: ${msg}`, "error");
    }
  }
}

/**
 * Which server /llama-load loads on: the provider the current model points
 * at when it answers, otherwise the reachable ones (single → use it, several
 * → ask). Pinning is a preference, not a trap: with the pinned server down the
 * command would be unusable.
 */
async function pickLoadServer(
  ctx: ExtensionCommandContext,
): Promise<{ server: ServerConfig; info: ServerInfo[] } | undefined> {
  const info = await gatherServers();
  const reachable = info.filter((s) => s.ready);
  const currentProvider = (ctx.model as any)?.provider;
  const preferred = PROVIDER_IDS.includes(currentProvider || "")
    ? info.find((s) => s.server.id === currentProvider)
    : undefined;

  if (reachable.length === 0) {
    ctx.ui.notify(
      preferred ? `${preferred.server.name} unreachable` : "no configured server reachable",
      "error",
    );
    return undefined;
  }
  if (preferred?.ready) return { server: preferred.server, info };

  if (reachable.length === 1) {
    if (preferred) {
      ctx.ui.notify(`${preferred.server.name} unreachable — using ${reachable[0].server.name}`, "warning");
    }
    return { server: reachable[0].server, info };
  }
  const names = reachable.map((s) => s.server.name);
  const choice = ctx.hasUI ? await ctx.ui.select("Load model on which server:", names) : names[0];
  if (!choice) return undefined;
  const picked = reachable.find((s) => s.server.name === choice);
  return picked ? { server: picked.server, info } : undefined;
}

async function loadModelCmd(pi: ExtensionAPI, ctx: ExtensionCommandContext, modelArg: string): Promise<void> {
  const picked = await pickLoadServer(ctx);
  if (!picked) return;
  let server = picked.server;
  const info = picked.info;

  // An explicit id may live on another reachable server
  if (modelArg) {
    const has = (s: ServerInfo) => s.models.some((m) => matchModel(m, modelArg));
    if (!has(info.find((s) => s.server.id === server.id)!)) {
      const other = info.find((s) => s.ready && has(s));
      if (other) {
        ctx.ui.notify(`${modelArg} is on ${other.server.name}, not ${server.name} — loading there`, "info");
        server = other.server;
      }
    }
  }

  // Strata serves exactly one model per install; loading a different id
  // would silently load the configured one, so refuse it up front.
  const kindInfo = await detectServer(server);
  if (modelArg && kindInfo.kind === "strata" && kindInfo.strataModel && modelArg !== kindInfo.strataModel) {
    ctx.ui.notify(`${server.name} (Strata) serves one model: ${kindInfo.strataModel} — ${modelArg} is not it`, "error");
    return;
  }

  if (modelArg) {
    let loaded = false;
    try {
      await loadModelAndWait(server, modelArg, (s) => setLoadProgress(ctx, s));
      ctx.ui.notify(`Loaded ${modelArg} on ${server.name}`, "info");
      loaded = true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("already running") || msg.includes("already loaded")) {
        ctx.ui.notify(`${modelArg} is already loaded`, "info");
        loaded = true;
      } else {
        ctx.ui.notify(`Failed to load: ${msg}`, "error");
      }
    }
    if (loaded) await switchToLoaded(pi, ctx, server, modelArg);
    return;
  }

  // Opening the picker is the moment a user wants a model available, so this is
  // where a refresh belongs: a model added to a server since the session started
  // becomes loadable and switchable (there is no manual sync command). The
  // picker's fetch is stashed — the refresh consumes it instead of re-fetching.
  stashCatalogs(info);
  await ctx.modelRegistry.refresh({ providers: [server.id] }).catch(() => {});

  const inspector = new ModelInspector(server);
  let models = (await inspector.list()).filter((m) => !isAutoExposedCacheEntry(m));

  // Strata lists its model in /models only while the engine is (or was) up;
  // /health knows the configured id either way.
  if (models.length === 0 && kindInfo.kind === "strata" && kindInfo.strataModel) {
    models = [{ id: kindInfo.strataModel, status: { value: "unloaded" } }];
  }

  if (models.length === 0) {
    ctx.ui.notify("No models available on server", "error");
    return;
  }

  // Disambiguate duplicate display names (aliases) so each option maps 1:1
  // to a model — indexOf(choice) then finds the right entry.
  const nameCounts = new Map<string, number>();
  for (const m of models) {
    const name = m.aliases?.[0] || m.id;
    nameCounts.set(name, (nameCounts.get(name) || 0) + 1);
  }
  const options = models.map((m) => {
    const name = m.aliases?.[0] || m.id;
    const status = m.status?.value || "unknown";
    // A select list is plain text, so the state rides on its glyph plus the word
    // — never on colour alone. Unloaded is the default and stays bare.
    const known = STATUS_STATE[status];
    const label = (nameCounts.get(name) || 0) > 1 ? `${name} (${m.id})` : name;
    return `${known?.glyph ?? "\u25cb"} ${label}${known && status !== "unloaded" ? ` \u00b7 ${status}` : ""}`;
  });

  const choice = await ctx.ui.select(`Load model on ${server.name}:`, options);
  if (!choice) return;

  const selectedIndex = options.indexOf(choice);
  const selected = models[selectedIndex];
  if (!selected) {
    ctx.ui.notify("Model not found", "error");
    return;
  }

  const displayName = selected.aliases?.[0] || selected.id;
  let loaded = false;
  try {
    await loadModelAndWait(server, selected.id, (s) => setLoadProgress(ctx, s));
    ctx.ui.notify(`Loaded ${displayName} on ${server.name}`, "info");
    loaded = true;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg.includes("already running") || msg.includes("already loaded")) {
      ctx.ui.notify(`${displayName} is already loaded`, "info");
      loaded = true;
    } else {
      ctx.ui.notify(`Failed to load: ${msg}`, "error");
    }
  }
  if (loaded) await switchToLoaded(pi, ctx, server, selected.id);
}

// ── Session-start notice ──────────────────────────────────────────────

/** A loaded model on a reachable server, tagged with the server it lives on. */
interface LoadedCandidate {
  server: ServerConfig;
  id: string;
  name: string;
  aliases?: string[];
  status: string;
}

/**
 * Announce loaded models at session start so the user can see at a glance
 * whether the server's loaded model is the one Pi has selected.
 * A slot that does not answer is announced too — plainly, its models stay
 * registered from the last known catalog, so the line only states why they
 * cannot serve requests. The current model is unusable when its own server
 * doesn't answer or it isn't loaded there; then every loaded model on a
 * reachable server is a switch candidate (an unloaded-but-free server is not a
 * conflict, and neither is a load still in flight).
 */
async function announceLoadedModels(
  serverInfo: ServerInfo[],
  ctx: ExtensionContext,
  pi: ExtensionAPI,
): Promise<void> {
  const current = ctx.model;
  const currentProvider = (current as any)?.provider ?? "";
  const currentId = current?.id ?? "";
  const llamaCurrent = !!currentId && PROVIDER_IDS.includes(currentProvider);

  const own = llamaCurrent ? serverInfo.find((s) => s.server.id === currentProvider) : undefined;
  for (const { server, ready } of serverInfo) {
    if (!ready) ctx.ui.notify(`${EXT_LABEL}: ${server.name} not available`, "info");
  }

  const ownInspector = own?.ready && own.mode
    ? new ModelInspector(own.server, { data: own.models, mode: own.mode })
    : undefined;
  const candidates: LoadedCandidate[] = [];

  for (const { server, ready, models, mode } of serverInfo) {
    if (!ready || !mode || models.length === 0) continue;
    const inspector = server.id === currentProvider && ownInspector
      ? ownInspector
      : new ModelInspector(server, { data: models, mode });
    const loaded = await inspector.loadedModels().catch(() => []);

    for (const m of loaded) {
      const isCurrent = server.id === currentProvider && matchModel(m, currentId);
      ctx.ui.notify(
        `${EXT_LABEL}: ${m.name} ${m.status} on ${server.name}${isCurrent ? " — current model" : ""}`,
        "info",
      );
      if (!isCurrent) candidates.push({ server, ...m });
    }
  }

  // A non-llama current model is the user's choice: announce, never offer
  if (!llamaCurrent) return;

  // Current model loaded where it belongs → nothing to offer
  if (ownInspector) {
    if ((await ownInspector.loadedModels().catch(() => [])).some((m) => matchModel(m, currentId))) return;
    if ((await ownInspector.status(currentId).catch(() => "unknown")) === "loading") return;
  }

  // Nothing loaded anywhere → no conflict to resolve
  if (candidates.length === 0) return;
  const reason = own && !own.ready
    ? `current model ${currentId} is on ${own.server.name}, which is not available`
    : `current model ${currentId} is not loaded${own ? ` on ${own.server.name}` : ""}`;
  await autoSwitchToLoaded(pi, ctx, candidates, { provider: currentProvider, id: currentId }, reason);
}

/**
 * Session-start switch: switch to a loaded model and report it — no dialog.
 * Confirming a state the user has just watched being announced, with one
 * obviously better answer (the current model works nowhere else), is a prompt
 * for its own sake.
 *
 * Candidate ranking is deterministic and the notification states what was
 * picked: a model on the current model's own server first (switching inside
 * one server changes less than switching servers), otherwise probe order —
 * server order as configured, then that server's own model-list order.
 *
 * Headless does nothing: `ctx.ui.notify` is a no-op there, and changing the
 * model of a run nobody is watching is worse than leaving it alone.
 *
 * Server state is re-probed before the switch: a load may have finished
 * (minutes for big models), a model may have unloaded, or a down server may
 * have come back since the announce.
 */
async function autoSwitchToLoaded(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  candidates: LoadedCandidate[],
  current: { provider: string; id: string },
  reason: string,
): Promise<void> {
  if (!ctx.hasUI) return;

  const target = candidates.find((c) => c.server.id === current.provider) ?? candidates[0];
  if (!target) return;

  // Race guard: re-probe every server (loads, unloads and reconnects happen
  // while the announce and the probes run).
  const fresh = await gatherServers();
  const freshOwn = fresh.find((s) => s.server.id === current.provider);
  if (freshOwn?.ready && freshOwn.mode) {
    const ownLoaded = await new ModelInspector(freshOwn.server, {
      data: freshOwn.models,
      mode: freshOwn.mode,
    }).loadedModels().catch(() => []);
    if (ownLoaded.some((m) => matchModel(m, current.id))) {
      ctx.ui.notify(`${EXT_LABEL}: ${current.id} loaded in the meantime — kept current model`, "info");
      return;
    }
  }
  const freshServer = fresh.find((s) => s.server.id === target.server.id);
  if (!freshServer?.ready || !freshServer.mode) {
    ctx.ui.notify(`${target.server.name} unreachable — kept current model`, "warning");
    return;
  }
  const freshLoaded = await new ModelInspector(freshServer.server, {
    data: freshServer.models,
    mode: freshServer.mode,
  }).loadedModels().catch(() => []);
  const freshTarget = freshLoaded.find((m) => m.id === target.id);
  if (!freshTarget) {
    ctx.ui.notify(`${EXT_LABEL}: ${target.name} no longer loaded — kept current model`, "warning");
    return;
  }
  const ok = await switchPiModel(pi, ctx, freshServer.server, freshTarget, freshServer.models);
  if (ok) {
    const label = freshTarget.aliases?.[0] || freshTarget.id;
    ctx.ui.notify(
      `${EXT_LABEL}: switched to ${label} on ${freshServer.server.name} — ${reason}`,
      "info",
    );
  }
}

// ── Extension Entry ───────────────────────────────────────────────────

// Pi-glue for the status bar (watch.ts): stale-safe theme + status access.
const watchGlue: WatchGlue = {
  getTheme: (ctx) => {
    try { return (ctx as ExtensionContext).ui.theme; } catch { return undefined; }
  },
  setStatus: (ctx, value) => setLlamaStatus(ctx as ExtensionContext, value),
};

// Pi-glue for prefill progress (prefill.ts): same status-bar slot as
// model loading, so it dedupes with the loading line.
const prefillGlue: PrefillGlue = {
  getTheme: (ctx) => {
    try { return (ctx as ExtensionContext).ui.theme; } catch { return undefined; }
  },
  set: (ctx, text) => setLlamaStatus(ctx as ExtensionContext, text),
};

// ── Sampling Tuning ───────────────────────────────────────────────
// The tuning lives in llama-metadata.json (entry.tuning, baked into the model
// record at build); a hand-written models.json modelOverrides entry wins over
// it (pi applies modelOverrides last). sampling.ts owns the semantics, this is
// the UI and the live apply.

const SAMPLING_HINTS: Record<SamplingKey, string> = {
  temperature: "0 = greedy · 1 = neutral · higher = more random",
  top_p: "> 0 and <= 1 · 1 = no truncation",
  top_k: "whole number · 0 = full vocabulary",
  min_p: "0..1 · 0 = off",
};

/**
 * pi exposes its settings read-only to extensions (getSettings), which is where
 * the per-model thinking level defaults live. The type package pinned here
 * predates that method, so it is reached through a narrow local type; a pi
 * without it degrades to "no per-model default" rather than failing.
 */
function piThinkingSettings(pi: ExtensionAPI): {
  defaultThinkingLevel?: string;
  modelThinkingLevels?: Record<string, string>;
} {
  const get = (pi as { getSettings?: () => any }).getSettings;
  try {
    return typeof get === "function" ? get.call(pi) ?? {} : {};
  } catch {
    return {};
  }
}

/** Overlay line for the current model: file reads only, never an API call. */
function samplingLineFor(pi: ExtensionAPI, model: ProviderModelConfig | undefined): string | undefined {
  const providerId = (model as any)?.provider;
  if (!model || !PROVIDER_IDS.includes(providerId)) return undefined;
  const entry = loadMetadataOverlay()[providerId]?.[model.id];
  const effective = composeOverride(readOverride(readModelsJson(), providerId, model.id), entry?.tuning);
  const defaults = entry?.sampling;
  const session = pi.getThinkingLevel();
  // Requests run at the live session level (clamped to the model's exposed
  // levels); per-model/global defaults only apply when pi (re)selects the model.
  const live = clampLevel(session as Level, exposedLevels(model as Record<string, any>)) as Level;
  const { level: onSwitch, source, clampedFrom } = effectiveLevel(
    model as Record<string, any>, providerId, model.id,
    piThinkingSettings(pi), session,
  );
  return samplingStatusLine(effective, defaults, live, switchNote(live, onSwitch, source, clampedFrom));
}

/**
 * Make a tuning change take effect in this session: the Model object pi holds
 * was composed before the write, so refresh the provider (which re-bakes the
 * tuning) and select the model again. setModel re-derives the thinking level
 * from settings, so the session level is restored afterwards.
 */
async function reapplyModel(
  pi: ExtensionAPI,
  ctx: ExtensionCommandContext,
  providerId: string,
  modelId: string,
): Promise<boolean> {
  const levelBefore = pi.getThinkingLevel();
  await ctx.modelRegistry.refresh({ providers: [providerId] }).catch(() => {});
  const fresh = ctx.modelRegistry.find(providerId, modelId);
  if (!fresh) return false;
  if (!(await pi.setModel(fresh))) return false;
  if (pi.getThinkingLevel() !== levelBefore) pi.setThinkingLevel(levelBefore);
  return true;
}

async function samplingCommand(pi: ExtensionAPI, ctx: ExtensionCommandContext): Promise<void> {
  const current = ctx.model;
  const providerId = (current as any)?.provider;
  if (!current || !PROVIDER_IDS.includes(providerId)) {
    ctx.ui.notify(`Current model is not a ${EXT_LABEL} model — switch to a local model first`, "error");
    return;
  }

  // The catalog lives in the model registry (native provider): refresh it —
  // consuming a stashed fetch when one is fresh — and list from there.
  await ctx.modelRegistry.refresh({ providers: [providerId] }).catch(() => {});
  const entries = ctx.modelRegistry
    .getAll()
    .filter((m) => (m as any).provider === providerId);
  if (entries.length === 0) {
    ctx.ui.notify(
      `no models for ${providerId} in pi's model list — is that server reachable?`,
      "error",
    );
    return;
  }

  // The composed model carries thinkingLevelMap/reasoning, which is what
  // decides the levels pi can use
  let modelId = current.id;
  if (entries.length > 1) {
    const ids = [current.id, ...entries.filter((e) => e.id !== current.id).map((e) => e.id)];
    const choice = await ctx.ui.select("Sampling: which model? (current model first)", ids);
    if (!choice || !ids.includes(choice)) return;
    modelId = choice;
  }
  const model = ctx.modelRegistry.find(providerId, modelId);
  if (!model) {
    ctx.ui.notify(`${modelId} is not in the model registry — is the server reachable?`, "error");
    return;
  }

  // The edit loop works on an in-memory overlay copy (one disk write at the
  // end); the hand-written modelOverrides layer is fixed for the session and
  // read once.
  const overlay = loadMetadataOverlay();
  if (!overlay[providerId]) overlay[providerId] = {};
  const entry = overlay[providerId][modelId] ?? (overlay[providerId][modelId] = {});
  const defaults = entry.sampling;
  const override = readOverride(readModelsJson(), providerId, modelId);
  const session = pi.getThinkingLevel();
  const live = clampLevel(session as Level, exposedLevels(model as Record<string, any>)) as Level;
  const { level: onSwitch, source, clampedFrom } = effectiveLevel(
    model as Record<string, any>, providerId, modelId,
    piThinkingSettings(pi), session,
  );
  const levelNote =
    live !== onSwitch
      ? `${live} · ${switchNote(live, onSwitch, source, clampedFrom)}`
      : clampedFrom
        ? `${live} (settings say "${clampedFrom}", the model does not expose it)`
        : live;
  const serverText = defaults ? formatSampling(defaults) : "unknown (no /props read for this model yet)";

  // Only exposed levels are offered: pi clamps the requested level before the
  // lookup, so an entry for a hidden level never applies and would look like a
  // tuning that does nothing. "all levels" is the global layer — a level entry
  // overrides it per key.
  const targets: SamplingTarget[] = ["all", ...exposedLevels(model as Record<string, any>)];
  const pickLevel = async (): Promise<SamplingTarget | undefined> => {
    const items = targets.map((t) => formatTargetItem(t, entry.tuning));
    const chosen = await ctx.ui.select(
      [`Sampling · ${modelId}`, `runs at ${levelNote} · server: ${serverText}`].join("\n"),
      items,
    );
    const i = items.indexOf(chosen ?? "");
    return i < 0 ? undefined : targets[i];
  };

  // Level -> key -> value, and a write lands back on the key list with fresh
  // annotations, so temperature, top_p, top_k can be tuned one after another.
  // Escape walks back the way pi's own selectors do (keys -> targets -> out);
  // pi already prints "↑↓ navigate  Enter select  Esc cancel" under the list.
  let at: SamplingTarget = "all";
  let needLevel = true;
  let dirty = false;

  for (;;) {
    if (needLevel) {
      const picked = await pickLevel();
      if (picked === undefined) break;
      at = picked;
      needLevel = false;
    }

    let backToLevels = false;
    while (!backToLevels) {
      const keyItems = SAMPLING_KEYS.map((key) =>
        formatKeyItem(at, key, keyProvenance(override, entry.tuning, defaults, at, key)),
      );
      const pick = await ctx.ui.select(
        `${modelId} · ${at === "all" ? "all levels (global)" : `${at} thinking`}`,
        keyItems,
      );
      // Esc (or a list that no longer matches) goes up to the target list
      const keyIndex = keyItems.indexOf(pick ?? "");
      if (keyIndex < 0) {
        needLevel = true;
        backToLevels = true;
        break;
      }
      const key = SAMPLING_KEYS[keyIndex];
      const where = `${modelId} · ${at === "all" ? "all levels" : at}`;
      const prov = keyProvenance(override, entry.tuning, defaults, at, key);
      // What this key falls back to when the layer being edited has nothing
      const beneath = keyProvenance(override, entry.tuning, defaults, "all", key);
      const beneathText = isOverride(beneath.source)
        ? `the models.json override (${num(beneath.value!)})`
        : beneath.source === "global" ? `all levels ${num(beneath.value!)}`
        : beneath.source === "server" ? `server ${num(beneath.value!)}`
        : "the server";
      const ownSource = at === "all" ? "global" : "level";

      const raw = await ctx.ui.input(
        `${key}: new ${at === "all" ? "global" : `${at} `}value (empty removes it \u2192 ${beneathText})`,
        SAMPLING_HINTS[key],
      );
      if (raw === undefined) break; // Esc: back to the key list

      let value: number | undefined;
      if (raw.trim()) {
        const parsed = parseSamplingValue(key, raw);
        if (parsed.error || parsed.value === undefined) {
          ctx.ui.notify(parsed.error ?? "invalid value", "error");
          continue;
        }
        value = parsed.value;
      } else if (prov.source !== ownSource) {
        // Nothing of this layer's own to remove — say where the value comes from
        ctx.ui.notify(
          `${where} · ${key}: nothing set here — ${
            isOverride(prov.source)
              ? `a hand-written models.json override holds this key — the tuning won't apply until it is removed there`
              : prov.source === "global" ? `it comes from all levels (${num(prov.value!)})`
              : prov.source === "server" ? `it is the server's own value (${num(prov.value!)})`
              : "the server decides this one"
          }`,
          "info",
        );
        continue;
      }

      if (value !== undefined && prov.source === ownSource && prov.value === value) {
        ctx.ui.notify(`${where} · ${key}: already ${num(value)}`, "info");
        continue;
      }

      const changed = setSampling(entry, at, key, value);
      if (!changed) {
        ctx.ui.notify(`${where} · ${key}: no change`, "info");
        continue;
      }
      dirty = true;
      // A fully cleared record leaves nothing to store
      if (Object.keys(entry).length === 0) delete overlay[providerId][modelId];
      // The next iteration recomputes from the in-memory overlay, so the list
      // shows the new value
      ctx.ui.notify(
        `${where} · ${key} ${value === undefined ? "removed" : `= ${num(value)}`}${
          isOverride(prov.source) ? " — the hand-written models.json override still wins" : ""
        }`,
        "info",
      );
    }
  }

  if (!dirty) return;
  saveMetadataOverlay(overlay);
  if (modelId !== current.id) {
    ctx.ui.notify(`sampling tuned for ${modelId} — applies when you switch to it`, "info");
    flushMetadataWrite(); // the refresh below would otherwise race the debounce
    return;
  }
  // One re-apply for the whole session of edits, not one per key; the
  // refresh reads the overlay from disk, so flush the debounce first
  flushMetadataWrite();
  const applied = await reapplyModel(pi, ctx, providerId, modelId);
  ctx.ui.notify(
    applied ? `sampling for ${modelId} applied to this session` : `sampling for ${modelId} saved; /reload to apply`,
    applied ? "info" : "warning",
  );
}

/** The `/llama-vram` menu: read the figures, pick, apply, stay open with fresh figures (so the cache visibly
 *  shrinks and grows); Esc leaves. A runtime reserve dies with the engine process, which the header says. */
async function vramMenu(ctx: ExtensionCommandContext, target: ServerConfig): Promise<void> {
  for (;;) {
    const view = await readVram(target);
    const header = [
      `${EXT_LABEL} · ${target.name}`,
      view.figures ? formatVram(view.figures) : `${target.name}: no VRAM figures — is it started with "vram_elastic": true?`,
      "the move is live (the expert cache gives way in ~100 ms); it lasts until the engine process stops",
    ].join("\n");
    const choices = vramChoices(view.figures, view.totalMib);
    const picked = await ctx.ui.select(header, choices.map((c) => c.label));
    const chosen = choices.find((c) => c.label === picked);
    if (!chosen) return;                              // Esc: leave, as pi's selectors do

    let mib: number | null = chosen.kind === "set" ? chosen.mib : null;
    if (chosen.kind === "custom") {
      const card = view.totalMib ? `the card has ${view.totalMib} MiB` : "the card total is unknown";
      const raw = await ctx.ui.input(`VRAM to keep free, MiB (empty changes nothing) — ${card}`, "e.g. 6144; 0 keeps nothing");
      if (raw === undefined) continue;                // Esc: back to the list
      if (!raw.trim()) continue;
      const parsed = parseVramArg(raw.trim());
      if (!parsed || !("mib" in parsed)) {
        ctx.ui.notify(`/llama-vram: a whole number of MiB (0 keeps nothing) — not "${raw.trim()}"`, "error");
        continue;
      }
      mib = parsed.mib;
    }
    try {
      const out = await setVramReserve(target, mib);
      ctx.ui.notify(`${target.name}: ${formatVram(out)}`, "info");
    } catch (err) {
      ctx.ui.notify(`${target.name}: ${(err as Error).message}`, "error");
    }
  }
}

/** `/llama-vram` — the VRAM a Strata engine keeps free for other GPU programs, live. */
async function vramCommand(ctx: ExtensionCommandContext, arg: string): Promise<void> {
  const req = parseVramArg(arg);
  if (!req) {
    ctx.ui.notify(`/llama-vram: <MiB> keeps that much free, "off" keeps nothing, "default" gives back the engine's own reserve — not "${arg}"`, "error");
    return;
  }
  const servers = resolveServers();
  const kinds = await Promise.all(servers.map((s) => detectServer(s)));
  const outcome = pickVramTarget(servers, kinds, (ctx.model as any)?.provider);
  if (!("target" in outcome)) {
    const named = (list: ServerConfig[]) => list.map((s) => s.name).join(", ");
    const noKnob = "only Strata shares VRAM with other programs \u2014 llama.cpp servers have no such knob";
    const switchFirst = (list: ServerConfig[]) =>
      `${named(list)} ${list.length === 1 ? "shares" : "share"} VRAM \u2014 switch to a model on ${list.length === 1 ? "it" : "one of them"} first`;
    if (outcome.why === "no-strata") {
      ctx.ui.notify(outcome.servers ? `${EXT_LABEL}: ${noKnob}` : `${EXT_LABEL}: no server configured`, "error");
    } else if (outcome.why === "ambiguous") {
      ctx.ui.notify(`${EXT_LABEL}: ${named(outcome.strata)} serve Strata and pi runs on neither \u2014 switch to a model on one first`, "error");
    } else {
      const alt = outcome.strata.length ? `; ${switchFirst(outcome.strata)}` : ` \u2014 ${noKnob}`;
      ctx.ui.notify(`${EXT_LABEL}: pi runs on ${outcome.current.name}, which is ${kindLabel(outcome.kind)} \u2014 no VRAM knob there${alt}`, "error");
    }
    return;
  }
  const target = outcome.target;
  if ("show" in req) {
    if (ctx.hasUI) {
      await vramMenu(ctx, target);
      return;
    }
    const v = await fetchVram(target);
    ctx.ui.notify(v ? `${target.name}: ${formatVram(v)}` : `${target.name}: no VRAM figures — is it started with "vram_elastic": true?`, "info");
    return;
  }
  try {
    const v = await setVramReserve(target, req.mib);
    ctx.ui.notify(`${target.name}: ${formatVram(v)}`, "info");
  } catch (err) {
    ctx.ui.notify(`${target.name}: ${(err as Error).message}`, "error");
  }
}

export default function llamaLinkExtension(pi: ExtensionAPI) {
  // Register one native provider per configured server, for THIS runtime: the
  // bookkeeping is this closure's, so every factory run (one per session
  // replacement) registers against pi's new ModelRuntime.
  const registeredProviders = new Map<string, string>();
  reconcileProviders(pi, registeredProviders);

  pi.registerCommand("llama-model", {
    description: `${EXT_LABEL} status indicator`,
    handler: async (_args: string, ctx: ExtensionCommandContext) => {
      await showStatus(ctx, samplingLineFor(pi, ctx.model));
    },
  });

  pi.registerCommand("llama-unload", {
    description: "Unload the current local model",
    handler: async (_args: string, ctx: ExtensionCommandContext) => {
      await unloadModel(ctx);
    },
  });

  pi.registerCommand("llama-load", {
    description: "Load a local model (router mode)",
    handler: async (args: string, ctx: ExtensionCommandContext) => {
      await loadModelCmd(pi, ctx, args.trim());
    },
  });

  pi.registerCommand("llama-sampling", {
    description: "Tune sampling per thinking level (local model)",
    handler: async (_args: string, ctx: ExtensionCommandContext) => {
      await samplingCommand(pi, ctx);
    },
  });

  pi.on("session_start", async (_event: any, ctx: ExtensionContext) => {
    try {
      // Settings may have changed since load — (re)register providers so a
      // server added, removed, or moved needs no /reload
      reconcileProviders(pi, registeredProviders);
      // One /models fetch per server, shared by the provider refresh and the
      // loaded-model notice
      const serverInfo = await gatherServers();
      stashCatalogs(serverInfo);
      await ctx.modelRegistry
        .refresh({ providers: serverInfo.map((s) => s.server.id) })
        .catch(() => {});
      await announceLoadedModels(serverInfo, ctx, pi);
      // Offline guard: pi's offline mode (PI_OFFLINE=1 / --offline) skips the
      // network model discovery, so a reachable server with models still
      // yields an empty registry — say so instead of a silently missing list.
      // Runs last: a failure here must not swallow the switch above.
      try {
        const registry = ctx.modelRegistry.getAll();
        for (const s of serverInfo) {
          const n = filterExposed(s.models).length;
          if (s.ready && n > 0 && !registry.some((m) => (m as any).provider === s.server.id)) {
            ctx.ui.notify(
              `${EXT_LABEL}: ${s.server.name} serves ${n} model(s), none in pi's model list — pi's offline mode (PI_OFFLINE=1) disables model discovery; run pi online once to populate it`,
              "warning",
            );
          }
        }
      } catch { /* no registry listing available — skip */ }
    } catch {}
  });

  // ── Inflight Progress (auto-load) ───────────────────────────────────

  // No persistent server connection: the progress display runs only
  // while a provider request is in flight — see the
  // before/after_provider_request hooks below.

  pi.on("session_shutdown", async () => {
    stopInflightWatch();
    stopPrefillWatch();
    clearCatalogStash();
    flushMetadataWrite();
    clearCaches();
    resetDiscoveryState();
  });

  // ── Additional Commands ─────────────────────────────────────────────

  pi.registerCommand("llama-version", {
    description: "Report the build each configured server answers with, one row per server",
    handler: async (_args: string, ctx: ExtensionCommandContext) => {
      const servers = resolveServers();
      const [kinds, builds] = await Promise.all([
        Promise.all(servers.map((s) => detectServer(s))),
        Promise.all(servers.map((s) => fetchBuild(s))),
      ]);
      const rows: BuildRow[] = servers.map((s, i) => {
        const b = builds[i];
        return { name: s.name, kind: kinds[i].kind, build: b.build, why: b.build === null ? b.why : undefined };
      });
      if (!ctx.hasUI) {
        ctx.ui.notify(rows.map((r) => `${r.name} ${kindLabel(r.kind)} ${formatBuild(r)}`).join("  \u00b7  "), "info");
        return;
      }
      await showVersions(ctx, rows);
    },
  });

  pi.registerCommand("llama-vram", {
    description: "Show or move the VRAM Strata keeps free for other GPU programs",
    handler: async (args: string, ctx: ExtensionCommandContext) => {
      await vramCommand(ctx, args.trim());
    },
  });

  // ── Event Handlers ──────────────────────────────────────────────────

  pi.on("before_provider_request", (event, ctx) => {
    // Fresh prefill state for every request (own or not) — a cloud request
    // must never inherit a previous request's state.
    startPrefillWatch(prefillGlue, ctx);

    const model = ctx.model;
    const provider = (model as any)?.provider;
    if (!PROVIDER_IDS.includes(provider || "")) return;

    // Live progress in the status bar while the model auto-loads
    const server = resolveServers().find((s) => s.id === provider);
    if (server && model) {
      void startInflightWatch({ server, modelId: model.id, ctx, glue: watchGlue });
    }

    const payload = event.payload as Record<string, unknown> | undefined;
    const mods: Record<string, unknown> = { ...(payload ?? {}) };
    let changed = false;

    // Prefill progress in the status bar while the prompt is processed
    // (streaming only; ignored by servers without return_progress support)
    if (payload && typeof payload === "object" && !Array.isArray(payload) && payload.stream !== false) {
      mods.return_progress = true;
      changed = true;
    }

    const budget = thinkingBudgetFor(model!, pi.getThinkingLevel());
    if (budget !== undefined) {
      mods.thinking_budget_tokens = budget;
      changed = true;
    }

    return changed ? mods : undefined;
  });

  // Prefill progress chunks in the status bar (prefill.ts): the chunk
  // decides — nothing shows unless it carries prompt_progress. The type
  // package pinned here predates provider_stream_event (pi 1.0.x), so it is
  // reached through a narrow local type — a pi without it simply never fires
  // it (no line, everything else unchanged).
  (pi as ExtensionAPI & {
    on(event: "provider_stream_event", handler: (event: { data: unknown }) => void): void;
  }).on("provider_stream_event", (event) => {
    onPrefillChunk(event.data);
  });

  pi.on("agent_settled", () => {
    settlePrefill();
  });

  // /props metadata after first successful provider response
  // (model is guaranteed loaded by this point — no race with model loading)
  pi.on("after_provider_response", (event, ctx) => {
    // Headers arrive when the stream starts (with return_progress, right
    // after the first progress chunk — the model is loaded either way) —
    // stop the inflight watcher regardless of response status
    const provider = (ctx.model as any)?.provider;
    if (PROVIDER_IDS.includes(provider || "")) stopInflightWatch();

    if (event.status !== 200) return;
    if (!ctx.model) return;
    if (!PROVIDER_IDS.includes(provider || "")) return;
    void discoverModelMetadata(provider, ctx.model.id, {
      notify: (msg, type) => {
        try { ctx.ui.notify(msg, type); } catch { /* stale context */ }
      },
      onStatus: (s) => setLlamaStatus(ctx, s),
      onUpdated: () => {
        // Rebuild the catalog in the registry so the new overlay (thinking
        // levels, context size) is picked up on the next switch
        void ctx.modelRegistry.refresh({ providers: [provider] }).catch(() => {});
      },
    });
  });

}
