/**
 * server.ts — local model-server interaction layer (slots, health, catalog).
 *
 *  • settings-driven server resolution (local-1/local-2 slots) + per-server auth
 *  • JSON RPC + SSE HTTP clients
 *  • endpoint helpers (slots, metrics, v1 models, load)
 *  • load-wait state machine (SSE hints + /models polling)
 *  • cached ModelInspector over /models + /props + /slots + /metrics + /v1
 *
 * No pi runtime dependency (type-only imports), so the pure parts
 * (parsing, resolution, mode detection) are testable directly.
 */
import { statSync } from "node:fs";
import { join } from "node:path";
import { loadExtSettings, agentDir, readPiSettingsJson, settingsExtPath } from "./ext-settings";

// ── Constants ───────────────────────────────────────────────────────────

// Prefix for every notice, command description and status header this
// extension emits — it attributes the message to the extension, never to a
// backend stack (a slot may serve llama-server, Strata, …).
export const EXT_LABEL = "llama-link";
export const API_KEY_PLACEHOLDER = "sk-placeholder";
// Slot ids, not engine names: what persists across a config edit is the
// endpoint, not the stack serving it (llama-server, Strata, …).
export const PROVIDER_IDS = ["local-1", "local-2"];

const kindCache = new Map<string, ServerKindInfo>();
const RPC_TIMEOUT = 2000; // 2s timeout for all server requests
export const PROPS_TIMEOUT_MS = 120_000; // 2min timeout for /props (model loading can be slow)
export const STRATA_LOAD_TIMEOUT_MS = 600_000; // Strata POST /load blocks until the engine is ready (minutes, cold)
// Ceiling for polling /models after the load call returned. A server that
// accepts the load but never reports it loaded would otherwise hang the command
// forever; the blocking POST itself is not counted against this.
export const LOAD_POLL_TIMEOUT_MS = 600_000;

// ── Server Configs ──────────────────────────────────────────────────────

export interface ServerConfig {
  id: string;
  name: string;
  url: string;
}

export interface ServerInfo {
  server: ServerConfig;
  ready: boolean;
  /** The slot answered and refused the key (401/403). Something is listening and
   *  `/health` usually answers it, so this is a credential to fix, not a server to
   *  start — which is why it is kept apart from a plain `ready: false`. */
  needsKey?: boolean;
  models: ModelsDataProperty[];
  mode?: ServerMode;
}

/** Extension settings: the "llama-link" namespace of the shared
 *  settings-ext.json (defaults materialized on first load). */
export interface LlamaLinkSettings {
  serverUrl: string;
  secondaryUrl: string | null;
}

export const LLAMA_LINK_DEFAULTS: LlamaLinkSettings = {
  serverUrl: "http://127.0.0.1:9931",
  secondaryUrl: null,
};

// ── Types ───────────────────────────────────────────────────────────────

export interface ModelsDataProperty {
  id: string;
  aliases?: string[];
  status?: {
    value: string;
    args?: string[];
    failed?: boolean;
    exit_code?: number;
    // Present while value === "loading": { stages, current, value } (0–1)
    progress?: { stages?: unknown[]; current?: string; stage?: string; value?: number };
  };
  architecture?: { input_modalities: string[] };
  // Neither key is guaranteed: contextSize() reads n_ctx, then n_ctx_train, and
  // a server that reports only one is a normal catalog, not a broken one.
  meta?: { n_ctx?: number; n_ctx_train?: number };
}

export interface ModelsResponse {
  models?: ModelsDataProperty[]; // present in single mode, absent in router mode
  data: ModelsDataProperty[];
}

export type ServerMode = "single" | "router";

// ── Server kind (llama-server vs Strata) ────────────────────────────────

export type ServerKind = "llama-cpp" | "strata";

export interface ServerKindInfo {
  kind: ServerKind;
  /** The single model id Strata serves (its configured model), from /health. */
  strataModel?: string;
  /** Did /health answer at all? false = nothing is listening there. */
  reachable: boolean;
}

export interface HealthResponse {
  status?: string;
  /** What the endpoint says it is — Strata names itself; llama-server reports none. */
  service?: string;
  model?: string;
  max_context?: number;
  loaded?: boolean;
}

export function detectMode(res: ModelsResponse): ServerMode {
  return res.models ? "single" : "router";
}

export interface PropsResponse {
  error?: { code: number; message: string };
  is_sleeping: boolean;
  default_generation_settings?: {
    n_ctx: number;
  };
  /** What the server says its own build is: llama.cpp `b11717-848bbda90`,
   *  Strata `Strata 0.1.49.2`. Absent on builds old enough to not report it. */
  build_info?: string;
  /** llama.cpp router mode reports `role`; a single-model server does not. */
  role?: string;
  /** Router mode: how many models the server keeps resident at once
   *  (`/props` → `max_instances`). A single-model server holds one. */
  max_instances?: number;
}

export interface SlotNextToken {
  has_next_token?: boolean;
  has_new_line?: boolean;
  n_decoded: number;
  n_remain: number;
}

export interface SlotInfo {
  is_processing: boolean;
  n_ctx: number;
  // Object in older builds, array in current builds
  next_token?: SlotNextToken | SlotNextToken[];
}

/** Aggregate decoded/remaining tokens of a slot across next_token entries.
 *  Both are summed: a slot generating several completions has several
 *  remaining budgets, and "remaining" means the same total the decoded count
 *  does. 0 when nothing is reported. */
export function slotTokenProgress(slot: SlotInfo): { decoded: number; remain: number } {
  const t = slot.next_token;
  const items = t ? (Array.isArray(t) ? t : [t]) : [];
  let decoded = 0;
  let remain = 0;
  for (const item of items) {
    decoded += item.n_decoded || 0;
    if (item.n_remain > 0) remain += item.n_remain;
  }
  return { decoded, remain };
}

export interface MetricsData {
  prompt_tokens_per_second: number | null;
  predicted_tokens_per_second: number | null;
  requests_processing: number | null;
  requests_deferred: number | null;
}

export interface V1ModelMeta {
  n_vocab?: number;
  n_ctx_train?: number;
  n_params?: number;
  size?: number;
}

export interface V1ModelInfo {
  id: string;
  meta?: V1ModelMeta | null;
}

export interface V1ModelsResponse {
  data: V1ModelInfo[];
}

// ── Config Resolution ───────────────────────────────────────────────────

let cachedSettings: LlamaLinkSettings | undefined;
/** What the settings file looked like when cached (undefined = never read). */
let cachedSettingsStamp: string | undefined;

/**
 * Identity of the settings file: mtime plus size. The server list is user-editable
 * and every command re-resolves it, so the cache has to notice an edit by itself —
 * a stat per resolve is far cheaper than the read it saves, and watchers re-resolve
 * on every poll.
 */
function settingsStamp(): string {
  try {
    const st = statSync(settingsExtPath());
    return `${st.ino}:${st.mtimeMs}:${st.size}`;
  } catch {
    return "absent"; // no file yet: defaults, and the loader materializes one
  }
}

export function loadSettings(): LlamaLinkSettings {
  const stamp = settingsStamp();
  if (cachedSettings !== undefined && stamp === cachedSettingsStamp) return cachedSettings;
  cachedSettings = loadExtSettings("llama-link", LLAMA_LINK_DEFAULTS);
  // Stamped after the read: the loader materializes missing keys, writing the file
  cachedSettingsStamp = settingsStamp();
  return cachedSettings;
}

/** Drop the settings cache (e.g. after a settings patch or external edit). */
export function resetSettingsCache(): void {
  cachedSettings = undefined;
}

/** Drop the backend-kind cache: a different stack may answer the same URL. */
export function resetKindCache(): void {
  kindCache.clear();
}

/** Drop all module caches (settings + api keys + server kind) — used at session shutdown. */
export function clearCaches(): void {
  cachedSettings = undefined;
  cachedSettingsStamp = undefined;
  kindCache.clear();
}

/**
 * Which backend serves a URL: Strata or llama-server. Cached per server.
 * Signal: Strata's /health names itself (`service: "strata"`) and carries its
 * single configured model; llama-server's `{"status":"ok"}` carries neither. A
 * `service` self-report decides when it is present, so a server that says it is
 * not Strata is never outguessed by the indirect `model` field — that field only
 * carries the call for a Strata build too old to name its service.
 * /health answers while Strata's engine is down, unlike /props (503 until it is up).
 */
export async function detectServer(server: ServerConfig): Promise<ServerKindInfo> {
  const key = `${server.id}\u0000${server.url}`;
  const cached = kindCache.get(key);
  if (cached) return cached;
  let info: ServerKindInfo = { kind: "llama-cpp", reachable: false };
  try {
    const health = await rpc<HealthResponse>(server, "/health");
    const strata = health?.service
      ? health.service === "strata"
      : typeof health?.model === "string";
    info = strata
      ? { kind: "strata", strataModel: health.model, reachable: true }
      : { kind: "llama-cpp", reachable: true };
  } catch {}
  // Only a real answer is cached: a server that was not there may be up next time.
  if (info.reachable) kindCache.set(key, info);
  return info;
}

export function normalizeServerUrl(raw: unknown): string | undefined {
  if (typeof raw !== "string" || !raw.trim()) return undefined;
  try {
    const u = new URL(raw.trim());
    if (u.protocol !== "http:" && u.protocol !== "https:") return undefined;
    if (u.username || u.password || u.search || u.hash) return undefined;
    return u.toString().replace(/\/+$/, "");
  } catch {
    return undefined;
  }
}

export function resolveLocalUrl(): string {
  const envOverride = normalizeServerUrl(process.env.LLAMA_SERVER_URL);
  const settings = loadSettings();
  return envOverride || normalizeServerUrl(settings.serverUrl) || "http://127.0.0.1:9931";
}

export function resolveSecondaryUrl(): string | undefined {
  const settings = loadSettings();
  return normalizeServerUrl(settings.secondaryUrl);
}

export function resolveServers(): ServerConfig[] {
  const localUrl = resolveLocalUrl();
  const servers: ServerConfig[] = [
    { id: "local-1", name: `Local 1 (${localUrl.replace(/^https?:\/\//, "")})`, url: localUrl },
  ];

  const secondaryUrl = resolveSecondaryUrl();
  if (secondaryUrl) {
    servers.push({
      id: "local-2",
      name: `Local 2 (${secondaryUrl.replace(/^https?:\/\//, "")})`,
      url: secondaryUrl,
    });
  }

  return servers;
}

/**
 * The address-free server label (`Local 1`): one-line notices name a slot by
 * what pi's model ids already use, not by host:port. The full name (with the
 * address) is what the overlays and command output print — the address belongs
 * where the user goes to diagnose, not in a status line.
 */
export function shortName(server: ServerConfig): string {
  return server.name.replace(/\s\([^)]*\)$/, "");
}

/**
 * The one read of `auth.json` both lookups below share. `ttlMs = 0` is
 * deliberate: these run per slot at startup and per command, never per frame,
 * and an auth.json the operator just fixed has to work on the very next
 * command — the (mtime, size) dedup is what turns the two lookups per slot
 * into one parse, and no TTL is needed for that.
 */
function readAuthJson(): Record<string, unknown> | null {
  return readPiSettingsJson(join(agentDir(), "auth.json"), 0);
}

function resolveApiKeyFromDisk(serverId: string): string {
  const cfg = readAuthJson();
  if (!cfg) return API_KEY_PLACEHOLDER;
  // The server's own credential, exact id (hasStoredCredential does the same):
  // borrowing a sibling slot's key would send the wrong bearer token to the
  // second server and hide the "no API key configured" answer the user needs.
  const key = (cfg[serverId] as { key?: unknown } | undefined)?.key;
  return typeof key === "string" && key ? key : API_KEY_PLACEHOLDER;
}

export function resolveApiKey(serverId: string): string {
  // Delegate directly to readAuthJson() which already caches on (ino, mtimeMs, size),
  // so an auth.json fix works on the very next command without restarting the session.
  return resolveApiKeyFromDisk(serverId);
}

/**
 * True when auth.json holds a usable api_key credential under this exact
 * provider id — mirroring pi's CredentialStore lookup (exact id, no
 * cross-provider fallback). Sync uses it to keep apiKey out of models.json
 * when pi can resolve the key from auth.json itself.
 */
export function hasStoredCredential(serverId: string): boolean {
  const cred = readAuthJson()?.[serverId] as { type?: unknown; key?: unknown } | undefined;
  return cred?.type === "api_key" && typeof cred?.key === "string" && cred.key.length > 0;
}

// ── HTTP Client (per-server) ────────────────────────────────────────────

/** Extract error message from llama.cpp-style { error: { message } } payload */
export function extractError(payload: unknown, fallback: string): string {
  if (typeof payload !== "object" || payload === null) return fallback;
  const error = (payload as { error?: { message?: unknown } }).error;
  return typeof error?.message === "string" && error.message ? error.message : fallback;
}

/**
 * True for an rpc error the server refused on auth grounds (401/403). An HTTP
 * answer is itself proof of life, so a refusal is a different user problem from
 * nothing listening: `hasStoredCredential` then says whether a key is configured
 * at all or the configured one is simply wrong.
 */
export function isAuthError(err: unknown): boolean {
  const status = (err as { httpStatus?: unknown } | null | undefined)?.httpStatus;
  return status === 401 || status === 403;
}

export async function rpc<T>(server: ServerConfig, endpoint: string, body?: Record<string, unknown>, timeoutMs = RPC_TIMEOUT): Promise<T> {
  const url = `${server.url}${endpoint}`;
  const apiKey = resolveApiKey(server.id);
  const signal = AbortSignal.timeout(timeoutMs);

  let res: Response;
  try {
    res = await fetch(url, {
      method: body ? "POST" : "GET",
      headers: {
        ...(body ? { "Content-Type": "application/json" } : {}),
        ...(apiKey && apiKey !== API_KEY_PLACEHOLDER ? { Authorization: `Bearer ${apiKey}` } : {}),
      },
      body: body ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (err) {
    throw new Error(err instanceof TypeError ? `Connection failed: ${err.message}` : String(err));
  }

  // Read body first so we can extract error messages even on HTTP errors
  const text = await res.text();
  let payload: unknown;
  try { payload = JSON.parse(text); } catch { payload = undefined; }

  if (!res.ok) {
    // Carry the status code: a refusal (isAuthError) means the server is up and
    // rejected the credential, which every caller must not report as unreachable.
    const err: Error & { httpStatus?: number } = new Error(
      extractError(payload, `HTTP ${res.status}: ${res.statusText}`),
    );
    err.httpStatus = res.status;
    throw err;
  }

  if (payload === undefined) throw new Error(`Invalid JSON from ${endpoint}`);
  return payload as T;
}

// ── Additional Endpoints ────────────────────────────────────────────────

/** What one server reports about its own build. `why` says why there is nothing:
 *  it answers but names no build, or it does not answer at all. */
export type BuildInfo =
  | { build: string }
  | { build: null; why: "no-build-info" | "unreachable" };

/** Ask a server what it is. `/props?autoload=false` so a router is never asked
 *  to load a model to answer; a Strata engine that is down 503s `/props`, so its
 *  `/v1/status` `engine` figure is the fallback. */
export async function fetchBuild(server: ServerConfig): Promise<BuildInfo> {
  const kind = await detectServer(server);   // /health answers for Strata even while its engine is down
  if (!kind.reachable) return { build: null, why: "unreachable" };
  let propsAnswered = false;
  try {
    const props = await rpc<PropsResponse>(server, "/props?autoload=false");
    propsAnswered = true;
    if (typeof props.build_info === "string" && props.build_info) return { build: props.build_info };
  } catch {
    // /props 503s while a Strata engine is unloaded — its /v1/status still answers
  }
  let statusAnswered = false;
  if (kind.kind === "strata") {
    try {
      const st = await rpc<{ engine?: unknown }>(server, "/v1/status");
      statusAnswered = true;
      if (typeof st.engine === "string" && st.engine) return { build: st.engine };
    } catch { /* answers with no engine figure: nothing to say */ }
  }
  // If neither endpoint answered and kind came from a warm cache, re-check
  // /health before claiming the server "answers, reports no build".
  if (!propsAnswered && !statusAnswered) {
    try {
      await rpc<HealthResponse>(server, "/health");
    } catch {
      kindCache.delete(`${server.id}\u0000${server.url}`);
      return { build: null, why: "unreachable" };
    }
  }
  return { build: null, why: "no-build-info" };
}

export async function fetchSlots(server: ServerConfig, modelId?: string): Promise<SlotInfo[]> {
  const qs = modelId ? `?model=${encodeURIComponent(modelId)}` : "";
  try {
    return await rpc<SlotInfo[]>(server, `/slots${qs}`);
  } catch {
    return [];
  }
}

export function parsePrometheusMetrics(text: string): MetricsData {
  const metrics: MetricsData = {
    prompt_tokens_per_second: null,
    predicted_tokens_per_second: null,
    requests_processing: null,
    requests_deferred: null,
  };

  // No KV-cache entry: llama.cpp removed llamacpp:kv_cache_usage_ratio and
  // llamacpp:kv_cache_tokens in 797f2ac06 (#13660, 2025-05-21), and Strata reports
  // its cache share as vllm:kv_cache_usage_perc on /metrics/prometheus — neither
  // name appears in the /metrics text read here. Do not re-add a row for them.
  const map: Record<string, keyof MetricsData> = {
    "llamacpp:prompt_tokens_seconds": "prompt_tokens_per_second",
    "llamacpp:predicted_tokens_seconds": "predicted_tokens_per_second",
    "llamacpp:requests_processing": "requests_processing",
    "llamacpp:requests_deferred": "requests_deferred",
  };

  for (const line of text.split("\n")) {
    const trimmed = line.trim();
    if (trimmed.startsWith("#") || !trimmed) continue;
    for (const [name, key] of Object.entries(map)) {
      if (trimmed.startsWith(name)) {
        const next = trimmed[name.length];
        if (next !== " " && next !== "{" && next !== "\t") continue;
        const lastSpace = trimmed.lastIndexOf(" ");
        const value = parseFloat(trimmed.slice(lastSpace + 1));
        if (!isNaN(value)) {
          (metrics as any)[key] = value;
        }
        break;
      }
    }
  }
  return metrics;
}

export async function fetchMetrics(server: ServerConfig, modelId?: string): Promise<MetricsData> {
  const qs = modelId ? `?model=${encodeURIComponent(modelId)}` : "";
  try {
    const url = `${server.url}/metrics${qs}`;
    const apiKey = resolveApiKey(server.id);
    const res = await fetch(url, {
      headers: apiKey && apiKey !== API_KEY_PLACEHOLDER ? { Authorization: `Bearer ${apiKey}` } : {},
      signal: AbortSignal.timeout(RPC_TIMEOUT),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const text = await res.text();
    return parsePrometheusMetrics(text);
  } catch {
    return {
      prompt_tokens_per_second: null, predicted_tokens_per_second: null,
      requests_processing: null, requests_deferred: null,
    };
  }
}

export async function fetchV1Models(server: ServerConfig): Promise<V1ModelInfo[]> {
  try {
    const res = await rpc<V1ModelsResponse>(server, "/v1/models");
    return res.data || [];
  } catch {
    return [];
  }
}

export async function loadModel(server: ServerConfig, modelId: string): Promise<void> {
  if ((await detectServer(server)).kind === "strata") {
    // Strata: one configured model; POST /load blocks until the engine is
    // ready (minutes, cold). {} forces POST; Strata ignores the body.
    await rpc(server, "/load", {}, STRATA_LOAD_TIMEOUT_MS);
    return;
  }
  await rpc(server, "/models/load", { model: modelId }, 30_000);
}

export async function unloadModelOnServer(server: ServerConfig, modelId: string): Promise<void> {
  if ((await detectServer(server)).kind === "strata") {
    // Strata: POST /unload stops the engine process (frees RAM + VRAM);
    // up to ~20 s to exit. Throws HTTP 409 while a request is in flight.
    await rpc(server, "/unload", {}, 30_000);
    return;
  }
  await rpc(server, "/models/unload", { model: modelId });
}

// ── Strata VRAM sharing (POST /v1/vram) ─────────────────────────────────

/** What an engine keeps free for other GPU programs, and what its expert cache
 *  has left itself. Absent from a server without the knob: vanilla llama.cpp
 *  (no /v1/status at all), or a stack started without --vram-elastic. */
export interface VramStatus {
  reserve_mib: number | null;
  status?: string;                 // "ok", or "not loaded" (the engine is down: nothing resized yet)
  note?: string;                   // what happens instead, e.g. "applied when the model loads"
  elastic?: boolean;
  expert_slots?: number;
  expert_slots_full?: number;
  expert_cache_mib?: number;
  expert_cache_full_mib?: number;
  vram_free_mib?: number | null;
  prompt_chunk?: number;
}

/** One GET /v1/status read, no engine process touched: the engine's VRAM figures plus what the card totals.
 * `figures` is null when there are none to give: a server without the route (vanilla llama.cpp), a stack
 * without --vram-elastic, or an engine that is not running (its block then carries only "elastic"). */
export interface VramView {
  figures: VramStatus | null;
  totalMib: number | null;
}

export async function readVram(server: ServerConfig): Promise<VramView> {
  try {
    const st = await rpc<{
      vram?: VramStatus;
      machine?: { gpu?: { total_mib?: number | null } | null } | null;
      gpus?: { vram_total_bytes?: number | null }[] | null;
    }>(server, "/v1/status");
    const v = st.vram;
    // The card total: Strata reports MiB under machine.gpu; the llama.cpp fork reports bytes per GPU
    // under gpus[] (the menu's fractions read one card — multi-GPU reserves are per-device there).
    const totalMib =
      typeof st.machine?.gpu?.total_mib === "number"
        ? st.machine.gpu.total_mib
        : typeof st.gpus?.[0]?.vram_total_bytes === "number"
          ? Math.round(st.gpus[0].vram_total_bytes / 1_048_576)
          : null;
    return {
      figures: v && (typeof v.reserve_mib !== "undefined" || typeof v.expert_slots === "number") ? v : null,
      totalMib,
    };
  } catch {
    return { figures: null, totalMib: null };
  }
}

export async function fetchVram(server: ServerConfig): Promise<VramStatus | null> {
  return (await readVram(server)).figures;
}

/** A picker row: apply `mib` (null = the reserve the engine started with), or ask for a number first. */
export type VramChoice =
  | { kind: "set"; mib: number | null; label: string }
  | { kind: "custom"; label: string };

/** The `/llama-vram` menu: card-relative toggles, the engine's own start reserve, a custom number. A card whose total the
 *  server does not report gets no fractions — no invented ladder. `●` marks what the engine does right now. */
export function vramChoices(figures: VramStatus | null, totalMib: number | null): VramChoice[] {
  // undefined when the engine gave no figures at all: then nothing is marked, because nothing is known
  const now = figures && typeof figures.reserve_mib !== "undefined" ? figures.reserve_mib : undefined;
  const rows: VramChoice[] = [
    { kind: "set", mib: 0, label: `no buffer — the whole card for inference${now === 0 ? " ●" : ""}` },
  ];
  if (typeof totalMib === "number" && totalMib > 0) {
    for (const [share, frac] of [["\u00bc", 0.25], ["\u00bd", 0.5], ["\u00be", 0.75]] as const) {
      const mib = Math.round(totalMib * frac);
      rows.push({ kind: "set", mib, label: `${mib} MiB buffer — ${share} of the card's ${totalMib} MiB${now === mib ? " ●" : ""}` });
    }
  }
  rows.push({
    kind: "set",
    mib: null,
    label: `back to what the engine started with (its "--vram-reserve-mib")${now === null ? " ●" : ""}`,
  });
  rows.push({ kind: "custom", label: "a number of MiB of my own \u2026" });
  return rows;
}

/** Whose reserve `/llama-vram` may move, and when it may not. Raw state only —
 *  the words go in `index.ts`. */
export type VramTargetOutcome =
  | { target: ServerConfig }
  /** Pi runs on a configured server that has no such knob. */
  | { why: "current-server-unsupported"; current: ServerConfig; capable: ServerConfig[] }
  /** No configured server shares VRAM (`servers`: how many are configured). */
  | { why: "none"; servers: number }
  /** Several servers share VRAM, and pi runs on none of them. */
  | { why: "ambiguous"; capable: ServerConfig[] };

/** The knob belongs to the engine pi runs on: `knobs` runs parallel to `servers`
 *  — true where the server answered /v1/status with VRAM figures (Strata, or a
 *  llama.cpp build with the elastic-VRAM endpoints), false where it gave none.
 *  Capability, not identity: the fork answers exactly like Strata. A server
 *  without the knob refuses rather than reaching past it into another server's
 *  engine; only when pi runs on no configured local server (a cloud model, or
 *  none) does a lone knobbed server stand in. `providerId` is pi's current
 *  model's provider. */
export function pickVramTarget(
  servers: ServerConfig[],
  knobs: boolean[],
  providerId?: string,
): VramTargetOutcome {
  const capable = servers.filter((_s, i) => knobs[i]);
  const current = servers.findIndex((s) => s.id === providerId);
  if (current >= 0) {
    if (knobs[current]) return { target: servers[current] };
    return { why: "current-server-unsupported", current: servers[current], capable };
  }
  if (capable.length === 0) return { why: "none", servers: servers.length };
  if (capable.length === 1) return { target: capable[0] };
  return { why: "ambiguous", capable };
}

/** Move the reserve now (the expert cache shrinks or grows within ~100 ms). `mib` null:
 *  back to the reserve the engine was started with (its `--vram-reserve-mib`). */
export async function setVramReserve(server: ServerConfig, mib: number | null): Promise<VramStatus> {
  return rpc<VramStatus>(server, "/v1/vram", { reserve_mib: mib });
}

/** `/llama-vram` argument: "" shows, `off`/`0` clears the buffer (full speed), `default` gives back
 *  the engine's own start reserve, a number is the buffer in MiB. null: not one of these — the caller says so. */
export function parseVramArg(arg: string): { show: true } | { mib: number | null } | null {
  const a = arg.trim().toLowerCase();
  if (!a) return { show: true };
  if (a === "off" || a === "0") return { mib: 0 };
  if (a === "default") return { mib: null };
  const n = Number(a.replace(/[_, ]/g, ""));
  return Number.isInteger(n) && n > 0 ? { mib: n } : null;
}

/** The figures in words — one line, shared by the status row and by `/llama-vram`'s reply: the
 *  buffer the engine holds, what it started with, what the card has left. */
export function formatVram(v: VramStatus): string {
  const gib = (mib: number) => (mib / 1024).toFixed(1);
  const parts: string[] = [];
  if (typeof v.reserve_mib === "number") parts.push(v.reserve_mib ? `${v.reserve_mib} MiB buffer` : "no buffer");
  else if (v.reserve_mib === null) parts.push("buffer: the engine's own");   // asked for nothing, config included
  if (typeof v.expert_slots_full === "number" && typeof v.expert_cache_full_mib === "number") {
    // Strata counts each segment's share separately, so the mapped figure can sit a couple MiB over the
    // arena the engine allocated; never print a cache larger than the one it fits in. Mapped == allocated is
    // the untouched state — the arena is whole in VRAM — so it is printed once, not as a pair.
    const full = v.expert_cache_full_mib;
    const used = Math.min(v.expert_cache_mib ?? 0, full);
    const slots = typeof v.expert_slots === "number"
      ? (v.expert_slots === v.expert_slots_full ? `${v.expert_slots} slots` : `${v.expert_slots}/${v.expert_slots_full} slots`)
      : null;
    const bytes = used >= full ? `${gib(full)} GiB` : `${gib(used)}/${gib(full)} GiB`;
    parts.push(`expert cache ${[slots, bytes].filter(Boolean).join(", ")}`);
  }
  if (typeof v.vram_free_mib === "number") parts.push(`${v.vram_free_mib} MiB free on the card`);
  if (v.note) parts.push(v.note);
  return parts.join(" · ");
}

// ── SSE + Polling Model Load Detection ──────────────────────────────────

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(signal.reason ?? new Error("Cancelled")); return; }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", abort);
      resolve();
    }, ms);
    const abort = () => { clearTimeout(timer); reject(signal?.reason ?? new Error("Cancelled")); };
    signal?.addEventListener("abort", abort, { once: true });
  });
}

/**
 * A model's load state — the shape shared by a `/models` entry's `status`
 * object and a `/models/sse` event's `data`. server.ts reports it as-is; the
 * status-bar styling lives in watch.ts (formatLoadingProgress), so every
 * loading display — auto-load watcher, /llama-load, prefill — is the same.
 */
export interface LoadProgressState {
  status: string; // "loading" | "loaded" | "unloaded" | "sleeping"
  progress?: { current?: string; stage?: string; value?: number };
}

/**
 * Parse SSE stream from a Response body.
 * Yields parsed JSON objects from "data:" lines.
 */
export async function* parseSseStream(response: Response): AsyncGenerator<string> {
  if (!response.body) return;

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      // Normalize the ACCUMULATED buffer, not the chunk: an SSE server may use
      // CRLF, and the \r\n pair can straddle a chunk boundary, which a
      // per-chunk replace would miss (the event is then held until the stream
      // closes). Buffer stays small — complete events are popped each turn.
      buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, "\n");
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const lines = part.split("\n");
        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.startsWith("data:")) {
            const json = trimmed.slice(5).trim();
            if (json) yield json;
          }
        }
      }
    }

    if (buffer.trim()) {
      const lines = buffer.split("\n");
      for (const line of lines) {
        const trimmed = line.trim();
        if (trimmed.startsWith("data:")) {
          const json = trimmed.slice(5).trim();
          if (json) yield json;
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export async function watchModelEvents(
  server: ServerConfig,
  modelId: string,
  signal: AbortSignal,
  onProgress?: (data: LoadProgressState) => void,
): Promise<void> {
  const apiKey = resolveApiKey(server.id);
  try {
    const response = await fetch(`${server.url}/models/sse`, {
      headers: {
        "Accept": "text/event-stream",
        ...(apiKey && apiKey !== API_KEY_PLACEHOLDER ? { Authorization: `Bearer ${apiKey}` } : {}),
      },
      signal,
    });
    if (!response.ok || !response.body) return;

    for await (const jsonStr of parseSseStream(response)) {
      try {
        const event = JSON.parse(jsonStr);
        if (event.model !== modelId) continue;
        if (event.event === "model_status" || event.event === "status_change") {
          const status = event.data?.status;
          // Stop watching once settled — the poller is the source of truth
          if (status === "loaded" || status === "unloaded") return;
          if (onProgress) onProgress(event.data as LoadProgressState);
        }
      } catch { /* skip malformed events */ }
    }
  } catch {
    // SSE not available — will rely on polling
  }
}

/**
 * Wait until `modelId` (an id or an alias) answers `loaded` on `server`.
 *
 * Resolves the alias first — SSE events and the poll report the real id — and
 * answers with the `/models` response that proved the load, so the caller that
 * switches pi onto the model finds its entry in that catalog instead of asking
 * the server for the same list again. `preloaded` is a catalog the caller
 * already fetched for its own purposes (the picker, the startup probe): it
 * resolves the alias, it never decides the load.
 */
export async function loadModelAndWait(
  server: ServerConfig,
  modelId: string,
  onStatus?: (state: LoadProgressState | undefined) => void,
  timeoutMs = LOAD_POLL_TIMEOUT_MS,
  preloaded?: ModelsResponse,
): Promise<ModelsResponse> {
  // Accept aliases: SSE events and /models polling report the real id, so
  // resolve to it first (fall back to the given id if the server is down).
  let targetId = modelId;
  try {
    const res = preloaded ?? (await rpc<ModelsResponse>(server, "/models"));
    const entry = (res.data || []).find((m) => matchModel(m, modelId));
    if (entry) targetId = entry.id;
  } catch {}

  const watcher = new AbortController();
  const combinedSignal = watcher.signal;

  // Start SSE watcher in background for instant load detection
  const watchPromise = watchModelEvents(server, targetId, combinedSignal, (data) => {
    if (data?.status === "loading") onStatus?.(data);
  });

  try {
    // Set before loadModel: on Strata the POST /load blocks for minutes,
    // and the poll below only starts when it returns.
    onStatus?.({ status: "loading" });
    await loadModel(server, targetId);

    // Poll until loaded, with SSE events providing early hints.
    // Transient failures (503 while the server is busy, network blips) are
    // tolerated — the model keeps loading server-side, so we keep polling.
    const deadline = Date.now() + timeoutMs;
    let transientFailures = 0;
    let settled: ModelsResponse | undefined;
    while (true) {
      if (Date.now() >= deadline) {
        throw new Error(`Timed out waiting for ${targetId} to load (${Math.round(timeoutMs / 1000)}s)`);
      }
      let entry: ModelsDataProperty | undefined;
      try {
        settled = await rpc<ModelsResponse>(server, "/models");
        entry = settled.data.find((m) => m.id === targetId);
      } catch {
        if (++transientFailures >= 20) {
          // ~5s of consecutive failures — server is gone, not busy
          throw new Error("Server unreachable while waiting for model to load");
        }
        await sleep(250, combinedSignal);
        continue;
      }
      transientFailures = 0;

      if (entry?.status?.value === "loaded" || entry?.status?.value === "sleeping") return settled;
      if (entry?.status?.value === "unloaded" && entry?.status?.failed) {
        throw new Error(
          entry.status.exit_code !== undefined
            ? `Model exited with code ${entry.status.exit_code}`
            : "Model failed to load",
        );
      }

      await sleep(250, combinedSignal);
    }
  } finally {
    watcher.abort();
    await watchPromise.catch(() => {});
    onStatus?.(undefined);
  }
}

// ── Model Inspector ─────────────────────────────────────────────────────

export class ModelInspector {
  private cachedData: ModelsDataProperty[] | null = null;
  private cachedMode: ServerMode | null = null;
  private cachedProps: PropsResponse | null = null;
  private cachedSlots = new Map<string, SlotInfo[]>();
  private cachedMetrics = new Map<string, MetricsData>();
  private cachedV1Models: V1ModelInfo[] | null = null;

  constructor(
    private server: ServerConfig,
    preloaded?: { data: ModelsDataProperty[]; mode: ServerMode },
  ) {
    if (preloaded) {
      this.cachedData = preloaded.data;
      this.cachedMode = preloaded.mode;
    }
  }

  private async fetchData(): Promise<ModelsDataProperty[]> {
    if (!this.cachedData) {
      const res = await rpc<ModelsResponse>(this.server, "/models");
      this.cachedData = res.data || [];
      this.cachedMode = detectMode(res);
    }
    return this.cachedData;
  }

  private getMode(): ServerMode {
    if (!this.cachedMode) throw new Error("Data not loaded");
    return this.cachedMode;
  }

  async list(): Promise<ModelsDataProperty[]> {
    if (!this.cachedData) await this.fetchData();
    return this.cachedData!;
  }

  async status(modelIdOrAlias: string): Promise<string> {
    const data = await this.fetchData();
    // Alias-tolerant: a pi model id is the alias, not necessarily the server's
    // own model id.
    const model = data.find((m) => matchModel(m, modelIdOrAlias));
    if (!model) return "failed";

    // Router mode: status from /models data
    if (this.getMode() === "router" && model.status?.value) {
      return model.status.value;
    }
    // Single mode: /props is server-wide, cache it
    const props = await this.getProps();
    if (props.is_sleeping) return "sleeping";
    if (!props.error) return "loaded";
    if (props.error.code === 503) return "loading";
    if (props.error.code === 400 && props.error.message === "model is not loaded") return "unloaded";
    return model?.status?.value || "failed";
  }

  private async getProps(): Promise<PropsResponse> {
    if (!this.cachedProps) {
      try {
        this.cachedProps = await rpc<PropsResponse>(this.server, "/props");
      } catch {
        this.cachedProps = { is_sleeping: false, error: { code: 0, message: "props request failed" } };
      }
    }
    return this.cachedProps;
  }

  contextSize(modelId: string): number | null {
    const model = this.cachedData?.find((m) => m.id === modelId);
    return model ? resolveContextSize(model) : null;
  }

  capabilities(modelId: string): string[] {
    const model = this.cachedData?.find((m) => m.id === modelId);
    if (!model?.architecture) return ["text"];
    return (model.architecture.input_modalities || ["text"]).filter(
      (m) => m === "text" || m === "image",
    );
  }

  async loadedModels(): Promise<Array<{ id: string; name: string; aliases?: string[]; status: string }>> {
    const data = await this.fetchData();
    // Router mode: status is in /models data
    if (this.getMode() === "router") {
      const loaded: Array<{ id: string; name: string; aliases?: string[]; status: string }> = [];
      for (const model of data) {
        const value = model.status?.value;
        if (value === "loaded" || value === "sleeping") {
          loaded.push({ id: model.id, name: model.aliases?.[0] || model.id, aliases: model.aliases, status: value });
        }
      }
      return loaded;
    }
    // Single mode: check /props once for the server
    const props = await this.getProps();
    if (data.length === 0) return [];
    if (props.is_sleeping) {
      const model = data[0];
      return [{ id: model.id, name: model.aliases?.[0] || model.id, aliases: model.aliases, status: "sleeping" }];
    }
    if (!props.error) {
      const model = data[0];
      return [{ id: model.id, name: model.aliases?.[0] || model.id, aliases: model.aliases, status: "loaded" }];
    }
    return [];
  }

  /**
   * How many models this server can keep resident at once, when it says:
   * a router reports `max_instances` on /props; a single-model server holds
   * exactly one. `undefined` when a router does not report the number —
   * callers decide what unknown capacity means.
   */
  async maxInstances(): Promise<number | undefined> {
    if (this.getMode() !== "router") return 1;
    const props = await this.getProps();
    return typeof props.max_instances === "number" ? props.max_instances : undefined;
  }

  // ── Slots ───────────────────────────────────────────────────────────

  async getSlots(modelId?: string): Promise<SlotInfo[]> {
    const key = modelId ?? "";
    if (!this.cachedSlots.has(key)) {
      this.cachedSlots.set(key, await fetchSlots(this.server, modelId));
    }
    return this.cachedSlots.get(key)!;
  }

  /** Aggregate progress over the slots that are generating: decoded tokens
   *  and tokens still to generate, summed across them (see slotTokenProgress). */
  getSlotInfo(modelId?: string): { decoded: number; remain: number; totalSlots: number; activeSlots: number } {
    const slots = this.cachedSlots.get(modelId ?? "") || [];
    const active = slots.filter((s) => s.is_processing);
    let decoded = 0, remain = 0;
    for (const s of active) {
      const p = slotTokenProgress(s);
      decoded += p.decoded;
      if (p.remain > 0) remain += p.remain;
    }
    return { decoded, remain, totalSlots: slots.length, activeSlots: active.length };
  }

  // ── Metrics ─────────────────────────────────────────────────────────

  async getMetrics(modelId?: string): Promise<MetricsData> {
    const key = modelId ?? "";
    if (!this.cachedMetrics.has(key)) {
      this.cachedMetrics.set(key, await fetchMetrics(this.server, modelId));
    }
    return this.cachedMetrics.get(key)!;
  }

  // ── V1 Models (rich metadata) ──────────────────────────────────────

  async getV1Models(): Promise<V1ModelInfo[]> {
    if (!this.cachedV1Models) {
      this.cachedV1Models = await fetchV1Models(this.server);
    }
    return this.cachedV1Models;
  }

  async getModelMeta(modelId: string): Promise<V1ModelMeta | null> {
    const v1Models = await this.getV1Models();
    const m = v1Models.find((v) => v.id === modelId || v.id.endsWith("/" + modelId));
    return m?.meta || null;
  }
}

// ── Helpers ─────────────────────────────────────────────────────────────

export function isAutoExposedCacheEntry(m: ModelsDataProperty): boolean {
  // Auto-exposed HF cache entries have ID == hf-repo arg value
  const args = m.status?.args;
  if (args) {
    const idx = args.indexOf("--hf-repo");
    if (idx !== -1 && args[idx + 1] === m.id) return true;
  }
  return false;
}

/**
 * The server's own answer for a model's context size, or null when the server
 * did not report one. Callers must not replace null with a guess: this value
 * ends up in models.json as the model's contextWindow, which drives pi's
 * context stats and auto-compaction thresholds.
 */
export function resolveContextSize(m: ModelsDataProperty): number | null {
  // Router mode: parse from status.args (--ctx-size, -c, -ctx, or --fit-ctx).
  // Both spellings appear in argv (`--ctx-size 8192`, `--ctx-size=8192`), and
  // only a positive number is a context: a `0` here would become the model's
  // contextWindow and pi would size the session around it.
  if (m.status?.args) {
    const args = m.status.args;
    for (const flag of ["--ctx-size", "-c", "-ctx", "--fit-ctx"]) {
      const eq = `${flag}=`;
      for (let i = 0; i < args.length; i++) {
        const raw = args[i] === flag ? args[i + 1] : args[i].startsWith(eq) ? args[i].slice(eq.length) : undefined;
        if (!raw) continue;
        const parsed = parseInt(raw, 10);
        if (!isNaN(parsed) && parsed > 0) return parsed;
      }
    }
  }
  // Single mode: use meta.n_ctx, then n_ctx_train
  if (m.meta?.n_ctx) return m.meta.n_ctx;
  if (m.meta?.n_ctx_train) return m.meta.n_ctx_train;
  return null; // nothing reported — unknown, not a made-up default
}

export function matchModel(m: { id: string; aliases?: string[] }, piModelId: string): boolean {
  return m.id === piModelId || (m.aliases?.includes(piModelId) ?? false);
}

// ── Server Gathering ────────────────────────────────────────────────────

export async function gatherServers(): Promise<ServerInfo[]> {
  const servers = resolveServers();
  const serverInfo = await Promise.all(servers.map(async (server) => {
    let models: ModelsDataProperty[] = [];
    let mode: ServerMode | undefined;
    let ready = false;
    let needsKey = false;
    try {
      const res = await rpc<ModelsResponse>(server, "/models");
      models = res.data || [];
      mode = detectMode(res);
      ready = true;
    } catch (err) {
      needsKey = isAuthError(err);
    }
    return { server, ready, needsKey, models, mode };
  }));

  return serverInfo;
}
