/**
 * status.ts — what `/llama-model` shows: the state each server reports, drawn
 * through the shared ui-kit (ui-kit/README.md: Overlay anatomy).
 *
 * Two pure seams, both testable without a live server or a TUI:
 *   statusReport  reads ServerInfo[] (same seam as syncToModelsJson) and turns
 *                 it into per-server blocks + the counts the headline needs
 *   statusSpec    assembles those blocks into the kit's OverlaySpec
 * The box itself — chrome, wrapping, windowing, scroll keys, pre-emption
 * self-close — is the kit's, not this file's.
 */
import type {
  ExtensionCommandContext,
  ProviderModelConfig,
  Theme,
  ThemeColor,
} from "@earendil-works/pi-coding-agent";
import {
  gatherServers,
  ModelInspector,
  matchModel,
  isAutoExposedCacheEntry,
  detectServer,
  readVram,
  formatVram,
  PROVIDER_IDS,
  EXT_LABEL,
  type ServerInfo,
  type ServerKind,
  type MetricsData,
} from "./server";
import { raw, section, showOverlay, type Block, type OverlaySpec } from "./ui-kit";

/**
 * Model state: a glyph plus the theme role that carries it. The state word is
 * always printed next to the glyph, so the colour and the shape are both
 * redundant channels — neither one alone is load-bearing.
 */
export const STATUS_STATE: Record<string, { glyph: string; role: ThemeColor }> = {
  loaded: { glyph: "\u25cf", role: "success" }, // ●
  loading: { glyph: "\u25d0", role: "accent" }, // ◐
  sleeping: { glyph: "\u25d1", role: "accent" }, // ◑
  unloaded: { glyph: "\u25cb", role: "dim" }, // ○
  failed: { glyph: "\u2717", role: "error" }, // ✗
  offline: { glyph: "\u25a2", role: "error" }, // ▢
};
const UNKNOWN_STATE: { glyph: string; role: ThemeColor } = { glyph: "\u25cb", role: "dim" }; // ○ — a state this extension has never seen

export function stateMark(theme: Theme, state: string | undefined): string {
  const s = STATUS_STATE[state ?? ""] ?? UNKNOWN_STATE;
  return theme.fg(s.role, s.glyph);
}

export function formatParams(n: number | undefined): string {
  if (!n) return "?";
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(1)}B`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(0)}K`;
  return n.toString();
}

export function formatBytes(bytes: number | undefined): string {
  if (!bytes) return "?";
  if (bytes >= 1_073_741_824) return `${(bytes / 1_073_741_824).toFixed(1)} GB`;
  if (bytes >= 1_048_576) return `${(bytes / 1_048_576).toFixed(0)} MB`;
  return `${(bytes / 1024).toFixed(0)} KB`;
}

export function formatMetrics(m: MetricsData): string[] {
  const parts: string[] = [];
  if (m.predicted_tokens_per_second !== null) {
    parts.push(`Gen: ${m.predicted_tokens_per_second.toFixed(1)} tok/s`);
  }
  if (m.prompt_tokens_per_second !== null) {
    parts.push(`Prefill: ${m.prompt_tokens_per_second.toFixed(1)} tok/s`);
  }
  if (m.requests_processing !== null && m.requests_processing > 0) {
    parts.push(`${m.requests_processing} processing`);
  }
  if (m.requests_deferred !== null && m.requests_deferred > 0) {
    parts.push(`${m.requests_deferred} deferred`);
  }
  return parts;
}

/**
 * One server's section: its name plus the stack behind it (when /health answered
 * it) and its rows.
 */
export interface StatusBlock {
  title: string;
  lines: string[];
}

export interface StatusReport {
  blocks: StatusBlock[];
  servers: number;
  serversDown: number;
  models: number; // models the catalog offers (auto-exposed cache entries excluded)
  loaded: number; // ones with their weights in memory among them (loaded or sleeping)
  sleeping: boolean; // any sleeping model — see the caveat in statusSpec
  piModel?: string; // display id, when pi is running on one of these servers
}

/**
 * Read every configured server and describe it. `serverInfo` can be
 * pre-gathered (the same seam syncToModelsJson uses) so the reading of server
 * state is testable without a live server.
 */
export async function statusReport(
  theme: Theme,
  current: ProviderModelConfig | undefined,
  serverInfo?: ServerInfo[],
  samplingLine?: string,
): Promise<StatusReport> {
  const info = serverInfo ?? (await gatherServers());
  const currentProvider = (current as any)?.provider;
  const isLlamaModel = current && PROVIDER_IDS.includes(currentProvider);

  const report: StatusReport = {
    blocks: [],
    servers: info.length,
    serversDown: 0,
    models: 0,
    loaded: 0,
    sleeping: false,
  };

  for (const { server, ready, needsKey, models, mode } of info) {
    const lines: string[] = [];
    if (!ready) {
      report.serversDown++;
      // A refusal is not an outage: the slot answered, it just rejected the
      // credential. Naming the auth.json entry here is the remedy, at the place
      // the user comes to diagnose.
      report.blocks.push(
        needsKey
          ? {
              title: `${server.name} ${theme.fg("warning", `${STATUS_STATE.offline.glyph} no API key`)}`,
              lines: [`  ${theme.fg("dim", `add or replace the "${server.id}" entry in auth.json`)}`],
            }
          : {
              title: `${server.name} ${theme.fg("error", `${STATUS_STATE.offline.glyph} offline`)}`,
              lines: [],
            },
      );
      continue;
    }

    // Which stack answers this endpoint, named in the title so every model row
    // under it is attributable. Only an answer counts: an unanswered /health
    // leaves the kind unknown, and falling back to llama.cpp would be a guess.
    const kindInfo = await detectServer(server);
    const title = kindInfo.reachable
      ? `${server.name} ${theme.fg("dim", `\u00b7 ${kindLabel(kindInfo.kind)}`)}`
      : server.name;

    // The card is shared with other GPU programs when the stack keeps part of it free
    // (Strata, or a llama.cpp build with the elastic-VRAM endpoints): server-wide figures,
    // so they go under the server, not under a model. The answer is the gate — a server
    // without the knob simply gives no figures.
    const vram = await readVram(server);
    if (vram.figures) lines.push(`  ${theme.fg("dim", "VRAM:")} ${formatVram(vram.figures)}`);

    const inspector = new ModelInspector(server, models.length > 0 ? { data: models, mode: mode! } : undefined);
    const loadedModels = await inspector.loadedModels();

    // Pi model ids may be aliases — match server models by id or alias
    const isCurrent = (m: { id: string; aliases?: string[] }): boolean => {
      if (!isLlamaModel || !current || currentProvider !== server.id) return false;
      return matchModel(m, current.id);
    };

    loadedModels.sort((a, b) => Number(isCurrent(b)) - Number(isCurrent(a)));

    if (loadedModels.length === 0) {
      lines.push(`  ${theme.fg("dim", `${UNKNOWN_STATE.glyph} no model loaded`)}`);
    }

    for (const serverModel of loadedModels) {
      const { id, name, status } = serverModel;
      const contextSize = inspector.contextSize(id);
      const caps = inspector.capabilities(id);
      const isActive = isCurrent(serverModel);
      const isSleeping = status === "sleeping";
      if (isSleeping) report.sleeping = true;
      report.loaded++;

      lines.push(
        `  ${stateMark(theme, status)} ${theme.fg("text", name)} ${theme.fg("dim", `(${status})`)}` +
          (isActive ? ` ${theme.fg("accent", "\u2190")} ${theme.fg("accent", "pi")}` : ""),
      );
      lines.push(`     ${theme.fg("dim", "Context:")} ${contextSize === null ? "unknown" : contextSize.toLocaleString()} tokens · ${theme.fg("dim", "Input:")} ${caps.join(", ")}`);
      // Sampling in effect for the active model only — values the request will
      // actually carry, not a per-model list (file reads only, so a sleeping
      // model is safe to annotate)
      if (isActive && samplingLine) lines.push(`     ${samplingLine}`);

      // Skip live endpoints for sleeping models — they wake the model on the router
      if (!isSleeping) {
        const [meta, metrics] = await Promise.all([
          inspector.getModelMeta(id),
          inspector.getMetrics(mode === "router" ? id : undefined),
          // Warm the slots cache so the sync getSlotInfo below can read it
          inspector.getSlots(mode === "router" ? id : undefined),
        ]);

        if (meta) {
          const parts: string[] = [];
          if (meta.n_params) parts.push(`${formatParams(meta.n_params)} ${theme.fg("dim", "params")}`);
          if (meta.n_vocab) parts.push(`${formatParams(meta.n_vocab)} ${theme.fg("dim", "vocab")}`);
          if (meta.size) parts.push(`${formatBytes(meta.size)}`);
          if (meta.n_ctx_train) parts.push(`${theme.fg("dim", "Train ctx:")} ${meta.n_ctx_train.toLocaleString()}`);
          if (parts.length) {
            lines.push(`     ${parts.join(" · ")}`);
          }
        }

        const slotInfo = inspector.getSlotInfo(mode === "router" ? id : undefined);
        if (slotInfo.totalSlots > 0) {
          const genInfo: string[] = [`${slotInfo.activeSlots}/${slotInfo.totalSlots} ${theme.fg("dim", "slots")}`];
          if (slotInfo.decoded > 0) genInfo.push(`${slotInfo.decoded} ${theme.fg("dim", "tokens")}`);
          if (slotInfo.remain > 0) genInfo.push(`${slotInfo.remain} ${theme.fg("dim", "remaining")}`);
          lines.push(`     ${theme.fg("accent", "\u25b6")} ${genInfo.join(" · ")}`);
        }

        const metricLines = formatMetrics(metrics);
        if (metricLines.length) {
          lines.push(`     ${theme.fg("dim", metricLines.join(" · "))}`);
        }
      }
    }

    const allModels = await inspector.list();
    const filteredModels = allModels.filter((m) => !isAutoExposedCacheEntry(m));
    report.models += filteredModels.length;
    if (filteredModels.length > 0) {
      lines.push(`  ${theme.fg("dim", "Models:")}`);
      for (const m of filteredModels) {
        const status = await inspector.status(m.id);
        const active = isCurrent(m);
        if (active) report.piModel = m.aliases?.[0] || m.id;
        lines.push(
          `    ${stateMark(theme, status)} ${theme.fg("text", m.aliases?.[0] || m.id)}` +
            (active ? ` ${theme.fg("accent", "\u2190")} ${theme.fg("accent", "pi")}` : ""),
        );
      }
    }

    report.blocks.push({ title, lines });
  }

  return report;
}

/**
 * The overlay spec. The headline answers "what is pi running on, and what is in
 * memory" before anything else; the caveat names the one thing this view does
 * not show on purpose; the key line decodes the state glyphs.
 */
export function statusSpec(theme: Theme, r: StatusReport): OverlaySpec {
  const head: string[] = [];
  if (r.piModel) head.push(theme.fg("accent", `pi: ${r.piModel}`));
  head.push(r.models ? `${r.loaded} in memory \u00b7 ${r.models} listed` : `no models on ${r.servers} server(s)`);
  if (r.serversDown) head.push(theme.fg("error", `${r.serversDown}/${r.servers} server(s) down`));

  const body: Block[] = r.blocks.map((b) => section(b.title, raw(() => b.lines)));

  const key =
    Object.entries(STATUS_STATE)
      .map(([state, s]) => `${theme.fg(s.role, s.glyph)} ${state}`)
      .join(" \u00b7 ") + ` \u00b7 ${theme.fg("accent", "\u2190")} pi (the model pi is running)`;

  return {
    title: `${EXT_LABEL} status`,
    headline: head.join("  \u00b7  "),
    caveat: r.sleeping
      ? "sleeping models report no live figures \u2014 probing them would wake them"
      : undefined,
    body,
    key,
  };
}

/** One server's row in `/llama-version`: what answers this endpoint, and what it says it is built from. */
export interface BuildRow {
  name: string;
  /** Absent when nothing answers: a dead slot's backend is unknown, not llama.cpp. */
  kind?: ServerKind;
  build: string | null;
  /** Why there is no build: answers but reports none, or nothing is listening. */
  why?: "no-build-info" | "unreachable";
}

/** What the stack behind an endpoint is, in the words the rest of the ext uses. */
export function kindLabel(kind: ServerKind): string {
  return kind === "strata" ? "Strata" : "llama.cpp";
}

/** The build text — what the server said, or why it said nothing. Untempered so the
 *  no-UI notify line and the overlay say the same thing. */
export function formatBuild(r: BuildRow): string {
  if (r.build) return r.build;
  return r.why === "unreachable" ? "not answering" : "answers, reports no build";
}

/** Server names carry their endpoint (`Local 1 (127.0.0.1:9931)`); the headline wants the slot, not the URL. */
function slotLabel(name: string): string {
  return name.split(" (")[0];
}

/** `/llama-version`: one row per configured server — no version here comes from a binary on PATH. */
export function versionSpec(theme: Theme, rows: BuildRow[]): OverlaySpec {
  return {
    title: `${EXT_LABEL} builds`,
    headline: rows
      .map((r) => `${slotLabel(r.name)} ${theme.fg(r.build ? "accent" : "error", formatBuild(r))}`)
      .join("  \u00b7  "),
    body: rows.map((r) =>
      section(
        r.name,
        raw(() => [
          `  ${r.kind ? `${theme.fg("dim", kindLabel(r.kind))} \u00b7 ` : ""}${theme.fg(r.build ? "text" : "error", formatBuild(r))}`,
        ]),
      ),
    ),
    caveat: "what each server reports about itself \u2014 not a binary on PATH",
  };
}

export async function showVersions(ctx: ExtensionCommandContext, rows: BuildRow[]): Promise<void> {
  await showOverlay(ctx, versionSpec(ctx.ui.theme, rows));
}

export async function showStatus(
  ctx: ExtensionCommandContext,
  samplingLine?: string,
): Promise<void> {
  const theme = ctx.ui.theme;
  const report = await statusReport(theme, ctx.model, undefined, samplingLine);
  await showOverlay(ctx, statusSpec(theme, report));
}
