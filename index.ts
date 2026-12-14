import type {
  ExtensionAPI,
  ExtensionCommandContext,
  ExtensionContext,
  ProviderModelConfig,
} from "@earendil-works/pi-coding-agent";
import { truncateToWidth } from "@earendil-works/pi-tui";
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
import { withUILock } from "./ui-lock";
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
  resetKindCache,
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
  shortName,
  isAuthError,
  hasStoredCredential,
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

// Slots already warned about this session: a refused key never fixes itself, so
// repeating the notice on every probe would be noise. Cleared at session_start —
// jiti keeps this module between sessions.
const warnedKeys = new Set<string>();

/** Why a slot is unusable, in the words that name the remedy: a refusal (the
 *  server answered and rejected the credential) is a key to fix, a non-answer a
 *  server to start. The address goes with the name — this line is what the user
 *  diagnoses from. */
function downWhy(server: ServerConfig, needsKey: boolean): string {
  return needsKey
    ? `${server.name} refuses its API key (auth.json "${server.id}")`
    : `${server.name} unreachable`;
}

/**
 * Warn about slots that answer but reject the key, once each per session.
 *
 * Without this the whole extension reports them as offline, which sends the user
 * looking for a server that is already running: `/health` is open on a
 * key-enforcing server, so only the authenticated endpoints say 401.
 */
function warnRefusedKeys(serverInfo: ServerInfo[], ctx: ExtensionContext): void {
  for (const s of serverInfo) {
    if (!s.needsKey || warnedKeys.has(s.server.id)) continue;
    warnedKeys.add(s.server.id);
    ctx.ui.notify(
      hasStoredCredential(s.server.id)
        ? `${EXT_LABEL}: ${s.server.name} refuses the key stored for it — replace it in auth.json`
        : `${EXT_LABEL}: ${s.server.name} requires an API key — add one under "${s.server.id}" to auth.json`,
      "warning",
    );
  }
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
  silent = false,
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
  // silent: the caller names the switch it made (the startup rescue reports the
  // dead model and the new one in one line) — two notices for one switch is noise
  if (!silent) ctx.ui.notify(`Current model → ${apiId}`, "info");
  return true;
}

/**
 * Resolve a server-side model entry by id or alias and switch Pi's current
 * model to it. Used for the /llama-load auto-switch.
 *
 * `settled` is the /models answer that proved the load (see loadModelAndWait):
 * reusing it keeps the switch from fetching a list the caller watched seconds
 * ago. A load that errored out has none, and this then fetches as before.
 */
async function switchToLoaded(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  server: ServerConfig,
  idOrAlias: string,
  settled?: ModelsResponse,
): Promise<void> {
  const res = settled ?? (await rpc<ModelsResponse>(server, "/models").catch(() => undefined));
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
  } catch (err) {
    ctx.ui.notify(downWhy(server, isAuthError(err)), "error");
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
      preferred ? downWhy(preferred.server, !!preferred.needsKey) : "no configured server reachable",
      "error",
    );
    return undefined;
  }
  if (preferred?.ready) return { server: preferred.server, info };

  if (reachable.length === 1) {
    if (preferred) {
      ctx.ui.notify(`${downWhy(preferred.server, !!preferred.needsKey)} — using ${reachable[0].server.name}`, "warning");
    }
    return { server: reachable[0].server, info };
  }
  const names = reachable.map((s) => s.server.name);
  const choice = ctx.hasUI ? await withUILock(() => ctx.ui.select("Load model on which server:", names)) : names[0];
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
    let settled: ModelsResponse | undefined;
    try {
      // The catalog this command already chose the server from resolves the
      // alias: the model was just found in it, so a second fetch would be
      // asking the same question twice.
      const catalog = info.find((s) => s.server.id === server.id)?.models;
      settled = await loadModelAndWait(
        server,
        modelArg,
        (s) => setLoadProgress(ctx, s),
        undefined,
        catalog ? { data: catalog } : undefined,
      );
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
    if (loaded) await switchToLoaded(pi, ctx, server, modelArg, settled);
    return;
  }

  // Opening the picker is the moment a user wants a model available, so this is
  // where a refresh belongs: a model added to a server since the session started
  // becomes loadable and switchable (there is no manual sync command). The
  // picker's fetch is stashed — the refresh consumes it instead of re-fetching.
  stashCatalogs(info.filter((s) => s.server.id === server.id));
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

  const choice = await withUILock(() => ctx.ui.select(`Load model on ${server.name}:`, options));
  if (!choice) return;

  const selectedIndex = options.indexOf(choice);
  const selected = models[selectedIndex];
  if (!selected) {
    ctx.ui.notify("Model not found", "error");
    return;
  }

  const displayName = selected.aliases?.[0] || selected.id;
  let loaded = false;
  let settled: ModelsResponse | undefined;
  try {
    // `selected` is a real id from the list just fetched for the picker;
    // handing that list over saves loadModelAndWait's alias-resolution fetch.
    settled = await loadModelAndWait(
      server,
      selected.id,
      (s) => setLoadProgress(ctx, s),
      undefined,
      { data: models },
    );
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
  if (loaded) await switchToLoaded(pi, ctx, server, selected.id, settled);
}

// ── Session-start line ────────────────────────────────────────────────

/**
 * State word for the startup line. `unloaded` and `failed` are one phrase: to
 * the user both mean no context is resident and the model may or may not be in
 * RAM, and the phrase is not a call to action — loading is what the user
 * decides, not what this line suggests.
 */
const STARTUP_STATE_WORD: Record<string, string> = {
  loaded: "loaded",
  loading: "loading",
  sleeping: "sleeping",
  unloaded: "not loaded",
  failed: "not loaded",
};

/**
 * The session-start line: ONE notify, naming where pi's model lives.
 *
 * One call, because pi gives every extension one status line: `showStatus`
 * rewrites the tail pair of the transcript while it is still the last thing
 * there, so a second info notify — from this extension, from another one, or
 * from pi's own statuses — erases the first. Whatever the startup has to say
 * therefore has to fit in one string.
 *
 * What it says: pi's own header already names the current model, so the line
 * adds the one fact pi cannot know — whether that model is resident on the slot
 * that serves it, in which state. When it is not resident, the line says what
 * is resident instead, and the server's capacity decides what happens next: at
 * `max_instances` 1 the resident model is about to be evicted by pi's first
 * request anyway, so pi switches onto it (free — no reload); above one the
 * models coexist, the choice stays the user's, and a full server warns that
 * loading pi's model evicts one of the residents. Addresses, server kind and
 * build stay in /llama-model.
 *
 * Silent: pi on a model this extension does not serve (nothing local to
 * report), and a slot that does not answer while another serves pi's model — a
 * down slot is not news then, only its unreachability is when pi cannot be
 * served at all, which is the `no local server reachable` case.
 */
const STARTUP_WIDGET_KEY = "llama-startup";
let startupNoticeTimer: ReturnType<typeof setTimeout> | null = null;
let startupNoticeCtx: ExtensionContext | null = null;

function clearStartupNotice(ctx?: ExtensionContext | null): void {
  if (startupNoticeTimer) {
    clearTimeout(startupNoticeTimer);
    startupNoticeTimer = null;
  }
  const target = ctx ?? startupNoticeCtx;
  startupNoticeCtx = null;
  if (target?.hasUI && typeof target.ui?.setWidget === "function") {
    try { target.ui.setWidget(STARTUP_WIDGET_KEY, undefined); } catch { /* stale ctx */ }
  }
}

/**
 * Show the startup model status in a transient `belowEditor` slot so it never
 * leaves blank lines + permanent prose below pi's startup banner. Auto-clears
 * after 8s, on first `agent_start`, or on `session_shutdown`. Falls back to
 * `ctx.ui.notify` when `setWidget` is unavailable (e.g. minimal test stubs).
 */
function showStartupNotice(
  ctx: ExtensionContext,
  text: string,
  level: "info" | "warning" = "info",
): void {
  if (!ctx.hasUI) return;
  if (typeof ctx.ui?.setWidget !== "function") {
    ctx.ui.notify(text, level);
    return;
  }
  clearStartupNotice(ctx);
  startupNoticeCtx = ctx;
  const oneLine = text.replace(/\s+/g, " ").trim();
  const color = level === "warning" ? "warning" : "dim";
  ctx.ui.setWidget(
    STARTUP_WIDGET_KEY,
    (_tui, theme) => ({
      render: (width: number) => [truncateToWidth(theme.fg(color, oneLine), width)],
      invalidate: () => {},
    }),
    { placement: "belowEditor" },
  );
  startupNoticeTimer = setTimeout(() => {
    clearStartupNotice();
  }, 8_000);
  startupNoticeTimer.unref?.();
}

async function startupLine(
  serverInfo: ServerInfo[],
  ctx: ExtensionContext,
  pi: ExtensionAPI,
): Promise<void> {
  const current = ctx.model;
  const provider = (current as any)?.provider ?? "";
  const currentId = current?.id ?? "";
  if (!currentId || !PROVIDER_IDS.includes(provider)) return;

  const own = serverInfo.find((s) => s.server.id === provider);
  const reachable = serverInfo.filter((s) => s.ready && s.mode);

  if (reachable.length === 0) {
    showStartupNotice(ctx, `${EXT_LABEL}: no local server reachable`, "info");
    return;
  }

  // The slot that serves pi's model is the one that does not answer: that model
  // is unusable wherever it is registered, so a loaded model on a slot that
  // does answer is a rescue.
  if (!own?.ready || !own.mode) {
    await startupRescue(pi, ctx, serverInfo);
    return;
  }

  const inspector = new ModelInspector(own.server, { data: own.models, mode: own.mode });
  const state = await inspector.status(currentId).catch(() => "unknown");
  if (state !== "unloaded" && state !== "failed") {
    const word = STARTUP_STATE_WORD[state] ?? "state unknown";
    showStartupNotice(ctx, `${EXT_LABEL}: ${currentId} ${word} on ${shortName(own.server)}`, "info");
    return;
  }

  // pi's model is not resident on its own slot. What else is resident decides
  // the rest — one /models read already in hand, one /props read only once
  // something is.
  const resident = (await inspector.loadedModels().catch(() => []))
    .filter((m) => !matchModel(m, currentId));
  if (resident.length === 0) {
    showStartupNotice(ctx, `${EXT_LABEL}: ${currentId} not loaded on ${shortName(own.server)}`, "info");
    return;
  }

  const max = await inspector.maxInstances().catch(() => undefined);
  if (max === 1 && ctx.hasUI) {
    // The server holds one model: pi's first request autoloading its model
    // evicts the resident one, so switching onto it is free — no reload, and
    // nothing the user loaded elsewhere is lost. Headless does nothing (the
    // rescue rule): changing the model of a run nobody is watching.
    const ok = await switchPiModel(pi, ctx, own.server, resident[0], own.models, true);
    const label = resident[0].aliases?.[0] || resident[0].id;
    showStartupNotice(
      ctx,
      ok
        ? `${EXT_LABEL}: ${currentId} not loaded on ${shortName(own.server)} — switched to ${label}`
        : `${EXT_LABEL}: ${currentId} not loaded on ${shortName(own.server)}`,
      "info",
    );
    return;
  }

  // More than one resident fits (or the server does not say): pi's model and
  // the residents coexist — announce them, and warn when the server is full,
  // because then pi's first request evicts one of them.
  const names = resident.map((m) => m.aliases?.[0] || m.id).join(", ");
  const full = max !== undefined && resident.length >= max;
  showStartupNotice(
    ctx,
    full
      ? `${EXT_LABEL}: ${shortName(own.server)} is full — ${names} loaded (${resident.length}/${max}); loading ${currentId} evicts one`
      : `${EXT_LABEL}: ${currentId} not loaded on ${shortName(own.server)} — ${names} loaded${max !== undefined ? ` (${resident.length}/${max})` : ""}`,
    full ? "warning" : "info",
  );
}

/**
 * Rescue switch for the case `startupLine` cannot serve pi: pi's own slot does
 * not answer, so any loaded model on a slot that does is the way to answer at
 * all. No dialog — confirming a state the user has just watched being probed,
 * with one obviously better answer, is a prompt for its own sake. Headless does
 * nothing: `ctx.ui.notify` is a no-op there, and changing the model of a run
 * nobody is watching is worse than leaving it alone.
 *
 * The pick is deterministic — probe order: server order as configured, then
 * that server's own model-list order — and the outcome is reported inside the
 * startup line itself, never as a second notify.
 *
 * Server state is re-probed before the switch: the candidate's loaded state has
 * to be read (the gather only fetched /models), a load may have finished on pi's
 * own slot meanwhile, or the candidate may have unloaded.
 */
async function startupRescue(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  serverInfo: ServerInfo[],
): Promise<void> {
  const currentProvider = (ctx.model as any)?.provider ?? "";
  const currentId = (ctx.model as any)?.id ?? "";
  const own = serverInfo.find((s) => s.server.id === currentProvider);
  const ownLabel = own ? shortName(own.server) : currentProvider;
  if (!ctx.hasUI) return; // headless: nothing to report, and no watcher to switch for

  // Re-probe, then read the loaded set of each slot that answers.
  const fresh = await gatherServers();
  const freshOwn = fresh.find((s) => s.server.id === currentProvider);
  if (freshOwn?.ready && freshOwn.mode) {
    // pi's own slot is back — report it like any other startup, no switch.
    const state = await new ModelInspector(freshOwn.server, {
      data: freshOwn.models,
      mode: freshOwn.mode,
    }).status(currentId).catch(() => "unknown");
    const word = STARTUP_STATE_WORD[state] ?? "state unknown";
    showStartupNotice(ctx, `${EXT_LABEL}: ${currentId} ${word} on ${shortName(freshOwn.server)}`, "info");
    return;
  }

  const reachable = fresh.filter((s) => s.ready && s.mode);
  let target: { server: ServerInfo; name: string; aliases?: string[]; id: string } | undefined;
  for (const s of reachable) {
    const loaded = await new ModelInspector(s.server, { data: s.models, mode: s.mode! })
      .loadedModels()
      .catch(() => []);
    // Any loaded model answers — including the same alias on another slot,
    // which is the best case: pi keeps its model and changes server.
    const m = loaded[0];
    if (m) {
      target = { server: s, ...m };
      break;
    }
  }

  if (!target) {
    showStartupNotice(ctx, `${EXT_LABEL}: ${ownLabel} not reachable`, "info");
    return;
  }
  const ok = await switchPiModel(pi, ctx, target.server.server, target, target.server.models, true);
  if (ok) {
    const label = target.aliases?.[0] || target.id;
    showStartupNotice(
      ctx,
      `${EXT_LABEL}: ${ownLabel} not reachable — switched to ${label} on ${shortName(target.server.server)}`,
      "info",
    );
  } else {
    // switchPiModel already reported why; say what remains true.
    showStartupNotice(ctx, `${EXT_LABEL}: ${ownLabel} not reachable — kept current model`, "info");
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
    const choice = await withUILock(() => ctx.ui.select("Sampling: which model? (current model first)", ids));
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
    const chosen = await withUILock(() =>
      ctx.ui.select(
        [`Sampling · ${modelId}`, `runs at ${levelNote} · server: ${serverText}`].join("\n"),
        items,
      ),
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
      const pick = await withUILock(() =>
        ctx.ui.select(
          `${modelId} · ${at === "all" ? "all levels (global)" : `${at} thinking`}`,
          keyItems,
        ),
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
      // What this key falls back to when the layer being edited has nothing —
      // strictly below it: a hand-written models.json override sits above every
      // tuning layer, and editing "all levels" would otherwise quote itself.
      const beneath = keyProvenance(undefined, at === "all" ? undefined : entry.tuning, defaults, "all", key);
      const beneathText = isOverride(beneath.source)
        ? `the models.json override (${num(beneath.value!)})`
        : beneath.source === "global" ? `all levels ${num(beneath.value!)}`
        : beneath.source === "server" ? `server ${num(beneath.value!)}`
        : "the server";
      const ownSource = at === "all" ? "global" : "level";
      const ownTuningVal =
        at === "all"
          ? entry.tuning?.samplingParams?.[key]
          : entry.tuning?.samplingParamsByThinkingLevel?.[at]?.[key];

      const raw = await withUILock(() =>
        ctx.ui.input(
          `${key}: new ${at === "all" ? "global" : `${at} `}value (empty removes it \u2192 ${beneathText})`,
          SAMPLING_HINTS[key],
        ),
      );
      if (raw === undefined) continue; // Esc: back to the key list

      let value: number | undefined;
      if (raw.trim()) {
        const parsed = parseSamplingValue(key, raw);
        if (parsed.error || parsed.value === undefined) {
          ctx.ui.notify(parsed.error ?? "invalid value", "error");
          continue;
        }
        value = parsed.value;
      } else if (ownTuningVal === undefined) {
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

      if (value !== undefined && ownTuningVal === value) {
        ctx.ui.notify(`${where} · ${key}: already ${num(value)}`, "info");
        continue;
      }

      const changed = setSampling(entry, at, key, value);
      if (!changed) {
        ctx.ui.notify(`${where} · ${key}: no change`, "info");
        continue;
      }
      dirty = true;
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
  // Prune once on exit (never mid-loop, which would detach `entry` and lose later edits)
  if (Object.keys(entry).length === 0) delete overlay[providerId][modelId];
  if (Object.keys(overlay[providerId]).length === 0) delete overlay[providerId];
  saveMetadataOverlay(overlay);
  if (modelId !== current.id) {
    ctx.ui.notify(`sampling tuned for ${modelId} — applies when you switch to it`, "info");
    // the refresh below would otherwise race the debounce
    const failed = flushMetadataWrite();
    if (failed) ctx.ui.notify(`tuning kept for this session, but llama-metadata.json was not written: ${failed}`, "warning");
    return;
  }
  // One re-apply for the whole session of edits, not one per key; the
  // refresh reads the overlay from disk, so flush the debounce first
  const failed = flushMetadataWrite();
  if (failed) ctx.ui.notify(`tuning kept for this session, but llama-metadata.json was not written: ${failed}`, "warning");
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
      view.figures ? formatVram(view.figures) : `${target.name}: no VRAM figures — is the engine started with --vram-elastic (or Strata's "vram_elastic": true)?`,
      "the move is live (the expert cache gives way in ~100 ms); it lasts until the engine process stops",
    ].join("\n");
    const choices = vramChoices(view.figures, view.totalMib);
    const picked = await withUILock(() => ctx.ui.select(header, choices.map((c) => c.label)));
    const chosen = choices.find((c) => c.label === picked);
    if (!chosen) return;                              // Esc: leave, as pi's selectors do

    let mib: number | null = chosen.kind === "set" ? chosen.mib : null;
    if (chosen.kind === "custom") {
      const card = view.totalMib ? `the card has ${view.totalMib} MiB` : "the card total is unknown";
      const raw = await withUILock(() => ctx.ui.input(`Buffer size in MiB (empty changes nothing) — ${card}`, "e.g. 6144; 0 = no buffer"));
      if (raw === undefined) continue;                // Esc: back to the list
      if (!raw.trim()) continue;
      const parsed = parseVramArg(raw.trim());
      if (!parsed || !("mib" in parsed)) {
        ctx.ui.notify(`/llama-vram: a whole number of MiB (0 = no buffer) — not "${raw.trim()}"`, "error");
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

/** `/llama-vram` — the VRAM buffer the engine holds for other GPU programs, live (Strata, or a
 *  llama.cpp build with the elastic-VRAM endpoints). */
async function vramCommand(ctx: ExtensionCommandContext, arg: string): Promise<void> {
  const req = parseVramArg(arg);
  if (!req) {
    ctx.ui.notify(`/llama-vram: <MiB> sets the buffer, "off" clears it, "default" gives back the engine's own — not "${arg}"`, "error");
    return;
  }
  const servers = resolveServers();
  // The answer is the gate: a server that gives VRAM figures has the knob, one that
  // gives none has not — capability, not which stack it claims to be.
  const views = await Promise.all(servers.map((s) => readVram(s)));
  const outcome = pickVramTarget(servers, views.map((v) => v.figures !== null), (ctx.model as any)?.provider);
  if (!("target" in outcome)) {
    const named = (list: ServerConfig[]) => list.map((s) => s.name).join(", ");
    const noKnob = "no server here shares VRAM with other programs \u2014 the knob lives on Strata and on elastic-VRAM llama.cpp builds";
    const switchFirst = (list: ServerConfig[]) =>
      `${named(list)} ${list.length === 1 ? "shares" : "share"} VRAM \u2014 switch to a model on ${list.length === 1 ? "it" : "one of them"} first`;
    if (outcome.why === "none") {
      ctx.ui.notify(outcome.servers ? `${EXT_LABEL}: ${noKnob}` : `${EXT_LABEL}: no server configured`, "error");
    } else if (outcome.why === "ambiguous") {
      ctx.ui.notify(`${EXT_LABEL}: ${named(outcome.capable)} share VRAM and pi runs on neither \u2014 switch to a model on one first`, "error");
    } else {
      const alt = outcome.capable.length ? `; ${switchFirst(outcome.capable)}` : ` \u2014 ${noKnob}`;
      ctx.ui.notify(`${EXT_LABEL}: pi runs on ${outcome.current.name}, which has no VRAM knob${alt}`, "error");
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
    ctx.ui.notify(v ? `${target.name}: ${formatVram(v)}` : `${target.name}: no VRAM figures — is the engine started with --vram-elastic (or Strata's "vram_elastic": true)?`, "info");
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
      // Settings may have changed since load — (re)register providers so a server
      // added, removed, or moved needs no /reload (loadSettings notices a changed
      // file by itself). jiti keeps this module across sessions: re-probe the
      // backend kinds (a different stack may answer the same URL), and the new
      // session's status slot starts empty while the dedup string is module state.
      resetKindCache();
      lastLlamaStatus = undefined;
      warnedKeys.clear();
      reconcileProviders(pi, registeredProviders);
      // One /models fetch per server, shared by the provider refresh and the
      // startup line
      const serverInfo = await gatherServers();
      stashCatalogs(serverInfo);
      warnRefusedKeys(serverInfo, ctx);
      await ctx.modelRegistry
        .refresh({ providers: serverInfo.map((s) => s.server.id) })
        .catch(() => {});
      await startupLine(serverInfo, ctx, pi);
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

  pi.on("agent_start", (_event, ctx) => {
    clearStartupNotice(ctx);
  });

  pi.on("session_shutdown", async (_event, ctx) => {
    clearStartupNotice(ctx);
    stopInflightWatch();
    stopPrefillWatch();
    clearCatalogStash();
    // Nothing left to report to: the UI is going away. A write that failed
    // earlier already surfaced at the tuning prompt that asked for it.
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
        // An unreachable slot answers nothing: report no kind rather than the
        // llama.cpp detectServer() falls back to (status.ts refuses that guess)
        return {
          name: s.name,
          kind: kinds[i].reachable ? kinds[i].kind : undefined,
          build: b.build,
          why: b.build === null ? b.why : undefined,
        };
      });
      if (!ctx.hasUI) {
        ctx.ui.notify(
          rows
            .map((r) => `${r.name} ${r.kind ? `${kindLabel(r.kind)} ` : ""}${formatBuild(r)}`)
            .join("  \u00b7  "),
          "info",
        );
        return;
      }
      await showVersions(ctx, rows);
    },
  });

  pi.registerCommand("llama-vram", {
    description: "Show or move the VRAM buffer Strata holds for other GPU programs",
    handler: async (args: string, ctx: ExtensionCommandContext) => {
      await vramCommand(ctx, args.trim());
    },
  });

  // ── Event Handlers ──────────────────────────────────────────────────

  pi.on("before_provider_request", (event, ctx) => {
    // Any new request ends the previous request's load watch: a cloud request
    // must not run under a llama status line left by a request that never got a
    // response (abort, connection reset).
    stopInflightWatch();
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
    // Turn over: nothing to watch any more, even if no response ever came back
    stopInflightWatch();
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
