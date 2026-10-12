/**
 * provider.ts — the model builder and the native provider.
 *
 * The builder (buildModels, resolveApiIds, filterExposed) turns one
 * server's live model list into pi model records. It is pure — the
 * metadata overlay and the previous catalog (pi's stored catalog) are
 * passed in — so it is fixture-testable.
 *
 * The native provider (pi ≥ 0.81.0) wraps the builder: pi registers it
 * once and calls refreshModels() on registry refreshes; the result is
 * persisted to models-store.json, which pi owns.
 */
import {
  type ApiKeyCredential,
  type Model,
  type Provider,
  type ProviderStreamOptions,
  type RefreshModelsContext,
} from "@earendil-works/pi-ai";
import { stream, streamSimple } from "@earendil-works/pi-ai/compat";
import {
  API_KEY_PLACEHOLDER,
  detectMode,
  isAutoExposedCacheEntry,
  resolveApiKey,
  resolveContextSize,
  resolveServers,
  rpc,
  type ModelsDataProperty,
  type ModelsResponse,
  type ServerConfig,
  type ServerInfo,
} from "./server";
import {
  applyMetadataOverlay,
  loadMetadataOverlay,
  migrateMetadataKeys,
  saveMetadataOverlay,
  type ModelMetadata,
} from "./metadata";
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

// ── Catalog stash ───────────────────────────────────────────────────────
//
// Extension-side /models fetches (session start, the load picker, a switch)
// stash their result here; a provider refresh consumes the stash instead of
// re-fetching. One-shot: a refresh with no stashed entry fetches fresh.
// This is what keeps every path at one fetch per server.

const catalogStash = new Map<string, ServerInfo>();

export function stashCatalogs(infos: ServerInfo[]): void {
  for (const info of infos) catalogStash.set(info.server.id, info);
}

export function clearCatalogStash(): void {
  catalogStash.clear();
}

function consumeStash(serverId: string): ServerInfo | undefined {
  const info = catalogStash.get(serverId);
  if (info) catalogStash.delete(serverId);
  return info;
}

/** One /models fetch for a single server (one gatherServers() entry). */
async function fetchServerInfo(server: ServerConfig): Promise<ServerInfo> {
  try {
    const res = await rpc<ModelsResponse>(server, "/models");
    return { server, ready: true, models: res.data || [], mode: detectMode(res) };
  } catch {
    return { server, ready: false, models: [] };
  }
}

/** The server's current config — the URL may have moved since registration. */
function liveServer(serverId: string): ServerConfig | undefined {
  return resolveServers().find((s) => s.id === serverId);
}

// ── Native provider ─────────────────────────────────────────────────────

/** Complete a BuiltModel record into a pi Model for this server. */
function toPiModel(server: ServerConfig, m: BuiltModel): Model<"openai-completions"> {
  return {
    ...m,
    name: m.id,
    api: "openai-completions",
    provider: server.id,
    baseUrl: server.url + "/v1",
  } as Model<"openai-completions">;
}

/**
 * Native provider for one configured llama.cpp server. The catalog is
 * built in memory (live /models + the llama-metadata.json overlay) and
 * published through pi's refresh; pi persists it to models-store.json.
 *
 * Auth has no login flow: the server is configured via settings-ext.json
 * (env overrides), and auth.json, when present, supplies the key. The
 * effective baseUrl is re-read from the live config on every resolve, so
 * a moved server needs no re-registration.
 */
export function createLlamaLinkProvider(server: ServerConfig): Provider<"openai-completions"> {
  let models: Model<"openai-completions">[] = [];

  return {
    id: server.id,
    name: server.name,
    baseUrl: server.url + "/v1",
    auth: {
      apiKey: {
        name: `${server.name} server`,
        // No credential (or a vanished server) means the provider is not
        // usable — models stay registered, requests will fail with a clear
        // error.
        check: async ({ credential }: { credential?: ApiKeyCredential }) =>
          liveServer(server.id)
            ? {
                type: "api_key",
                source: credential?.key ? "stored credential" : "settings",
              }
            : undefined,
        resolve: async ({ credential }: { credential?: ApiKeyCredential }) => {
          const live = liveServer(server.id);
          if (!live) return undefined;
          // pi's stored credential → auth.json key (with cross-provider
          // fallback) → "local": the built-in llama.cpp convention for a
          // keyless server
          const stored = resolveApiKey(server.id);
          const apiKey =
            credential?.key ?? (stored !== API_KEY_PLACEHOLDER ? stored : "local");
          return {
            auth: { apiKey, baseUrl: live.url + "/v1" },
            source: credential?.key ? "stored credential" : "settings",
          };
        },
      },
    },
    getModels: () => models,
    stream: (model, context, options) =>
      stream(model, context, options as ProviderStreamOptions | undefined),
    streamSimple: (model, context, options) => streamSimple(model, context, options),
    refreshModels: async (context: RefreshModelsContext) => {
      const live = liveServer(server.id);

      // Stored catalog first: pi's models-store.json outlives the session,
      // so a down server keeps its last known models (pi does this for the
      // built-in provider too).
      let restored: Model<"openai-completions">[] = [];
      if (context.stored) {
        restored = context.stored.models
          .filter((m) => m.provider === server.id && m.api === "openai-completions")
          .map((m) => m as Model<"openai-completions">);
        if (!(await context.publish({ update: () => { models = restored; } }))) return;
      }

      if (context.signal.aborted) return;

      const buildAndPublish = async (info: ServerInfo) => {
        if (context.signal.aborted || !info.ready || !live) return;
        const overlay = loadMetadataOverlay();
        const filtered = filterExposed(info.models);
        const apiIds = resolveApiIds(filtered);
        if (migrateMetadataKeys(overlay, server.id, apiIds)) saveMetadataOverlay(overlay);
        const built = buildModels(server.id, filtered, apiIds, overlay, restored).map((m) =>
          toPiModel(live, m),
        );

        // Unchanged catalog: the restored one is already live — no write.
        if (JSON.stringify(built) === JSON.stringify(restored)) return;

        await context.publish({
          persist: { models: built, checkedAt: Date.now() },
          update: () => { models = built; },
        });
      };

      // Stashed catalog: the ext already fetched it this cycle (session-start
      // notice, load picker) — publishing it costs the provider no network, so
      // it applies even when pi runs offline (PI_OFFLINE=1, e.g. a local
      // llama.cpp server behind an offline-mode shell). Consuming the stash
      // ends the cycle either way: a ready=false entry means the fetch failed,
      // and re-fetching would just repeat the failure.
      const stashed = consumeStash(server.id);
      if (stashed) {
        await buildAndPublish(stashed);
        return;
      }

      if (!context.allowNetwork || !live) return;

      await buildAndPublish(await fetchServerInfo(live));
    },
  };
}
