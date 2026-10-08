/**
 * prefill.ts — live prefill progress in pi's working line.
 *
 * llama-server streams prompt_progress chunks ({ total, cache, processed,
 * time_ms }) while the prompt is being processed, but only for streaming
 * requests that set return_progress — index.ts injects that flag for its
 * providers. The new router passes both the flag and the child's SSE
 * through untouched. The response decides the display: a chunk without
 * prompt_progress shows nothing, so non-progressing servers and every
 * other provider are byte-identical to before.
 *
 * Significance: a bar that appears for 200 ms is noise. The bar shows
 * only when the uncached total is above SIGNIFICANT_TOKENS (draw at once)
 * or prefill keeps running past SIGNIFICANT_MS. Cached tokens never count
 * as progress.
 *
 * Clear: generation start (first content delta / finish_reason in the
 * stream) or agent_settled (a stream that never shows a generation-start
 * chunk — error, abort, empty response). after_provider_response is NOT a
 * clear point: with return_progress the response headers arrive after the
 * first progress chunk, i.e. before prefill completes.
 *
 * All pi interaction goes through PrefillGlue (theme + working line),
 * injected by index.ts; no pi dependency.
 */

export interface PromptProgress {
  total: number;
  cache: number;
  processed: number;
  time_ms: number;
}

/** Significance thresholds — stop a bar flash on a short prefill. */
export const SIGNIFICANT_TOKENS = 1024;
export const SIGNIFICANT_MS = 1000;

const BAR_WIDTH = 10;

// ── Chunk parsing (pure) ──────────────────────────────────────────────

/** prompt_progress from a raw provider stream chunk, or undefined. */
export function readProgress(obj: unknown): PromptProgress | undefined {
  const pp = (obj as any)?.prompt_progress;
  if (!pp || typeof pp !== "object") return undefined;
  if (typeof pp.total !== "number") return undefined;
  return {
    total: pp.total,
    cache: typeof pp.cache === "number" ? pp.cache : 0,
    processed: typeof pp.processed === "number" ? pp.processed : 0,
    time_ms: typeof pp.time_ms === "number" ? pp.time_ms : 0,
  };
}

/**
 * First chunk of the generated part of the stream. Progress chunks carry
 * a role-only delta (content: null) and are NOT a generation start.
 */
export function isGenerationStart(obj: unknown): boolean {
  const choice = (obj as any)?.choices?.[0];
  const delta = choice?.delta;
  if (choice?.finish_reason != null) return true;
  if (delta == null) return false;
  return (
    (typeof delta.content === "string" && delta.content.length > 0) ||
    Array.isArray(delta.content) ||
    Array.isArray(delta.tool_calls) ||
    (typeof delta.reasoning_content === "string" && delta.reasoning_content.length > 0) ||
    (typeof delta.reasoning === "string" && delta.reasoning.length > 0)
  );
}

// ── State machine (pure over PrefillState) ────────────────────────────

export interface PrefillState {
  assessed: boolean;
  tracking: boolean;
  rendered: boolean;
  done: boolean;
  firstMs: number;
  prevProcessed: number;
  prevTimeMs: number;
  // Latest display values (meaningful while tracking).
  pct: number;
  etaSec: number | null;
  rate: number | null;
  processed: number;
  total: number;
}

export function freshPrefillState(): PrefillState {
  return {
    assessed: false,
    tracking: false,
    rendered: false,
    done: false,
    firstMs: 0,
    prevProcessed: 0,
    prevTimeMs: 0,
    pct: 0,
    etaSec: null,
    rate: null,
    processed: 0,
    total: 0,
  };
}

export type ChunkAction = "none" | "render" | "clear";

/**
 * Feed one raw stream chunk. nowMs: monotonic clock (performance.now()),
 * injectable for tests. Returns the UI action; "render" leaves the
 * display values on the state.
 */
export function handleChunk(state: PrefillState, obj: unknown, nowMs: number): ChunkAction {
  if (state.done) return "none";
  if (isGenerationStart(obj)) {
    state.done = true;
    return state.rendered ? "clear" : "none";
  }
  const pp = readProgress(obj);
  if (!pp) return "none";

  const uncachedTotal = Math.max(0, pp.total - pp.cache);
  if (!state.assessed) {
    state.assessed = true;
    state.firstMs = nowMs;
    if (uncachedTotal > SIGNIFICANT_TOKENS) state.tracking = true;
  } else if (!state.tracking && nowMs - state.firstMs > SIGNIFICANT_MS) {
    state.tracking = true;
  }
  if (!state.tracking) return "none";

  // Instantaneous rate from the delta between consecutive chunks — more
  // accurate than a cumulative rate when prefill speed drops as context
  // grows. The first tracked chunk has no predecessor → null.
  const dProcessed = pp.processed - state.prevProcessed;
  const dTimeMs = pp.time_ms - state.prevTimeMs;
  const rate = dProcessed > 0 && dTimeMs > 0 ? dProcessed / (dTimeMs / 1000) : null;
  state.prevProcessed = pp.processed;
  state.prevTimeMs = pp.time_ms;

  const computed = Math.max(0, pp.processed - pp.cache);
  state.pct = uncachedTotal > 0 ? Math.min(1, computed / uncachedTotal) : 1;
  state.processed = pp.processed;
  state.total = pp.total;
  state.rate = rate;
  const remaining = Math.max(0, pp.total - pp.processed);
  state.etaSec = rate != null && rate > 0 && remaining > 0 ? remaining / rate : null;
  state.rendered = true;
  return "render";
}

// ── Formatting (pure) ─────────────────────────────────────────────────

export function fmt(n: number): string {
  return n >= 1000 ? (n / 1000).toFixed(1) + "k" : String(n);
}

export function etaText(sec: number): string {
  if (sec < 1) return "gen now";
  if (sec < 60) return `gen in ~${Math.ceil(sec)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `gen in ~${m}m${s ? " " + s + "s" : ""}`;
}

/** Working line: label, bar, percent, processed/total, ETA. */
export function formatPrefill(state: PrefillState, theme: { fg: (c: string, s: string) => string }): string {
  const t = theme.fg;
  const filled = Math.round(state.pct * BAR_WIDTH);
  const parts: string[] = [
    t("muted", "prefill"),
    "[" + t("success", "█".repeat(filled)) + t("dim", "░".repeat(BAR_WIDTH - filled)) + "]",
    t("text", Math.round(state.pct * 100) + "%"),
    t("muted", `${fmt(state.processed)}/${fmt(state.total)}`),
  ];
  if (state.etaSec != null) parts.push(t("accent", etaText(state.etaSec)));
  return parts.join(" ");
}

// ── Session wiring (thin) ─────────────────────────────────────────────

export interface PrefillGlue {
  /** Current theme from ctx, or undefined if ctx is stale. */
  getTheme: (ctx: unknown) => any;
  /** Stale-safe working-line update: text, or undefined to restore pi's line. */
  set: (ctx: unknown, text: string | undefined) => void;
}

let state: PrefillState = freshPrefillState();
let glue: PrefillGlue | null = null;
let ctx: unknown = null;

/** Fresh state for every provider request (own or not) — a cloud request
 *  must never inherit a previous request's state. */
export function startPrefillWatch(g: PrefillGlue, c: unknown): void {
  state = freshPrefillState();
  glue = g;
  ctx = c;
}

export function onPrefillChunk(obj: unknown): void {
  if (!glue) return;
  const action = handleChunk(state, obj, performance.now());
  if (action === "clear") {
    glue.set(ctx, undefined);
    return;
  }
  if (action !== "render") return;
  const theme = glue.getTheme(ctx);
  if (!theme) return; // stale context
  glue.set(ctx, formatPrefill(state, theme));
}

/** Backstop clear (agent_settled): streams that never show a
 *  generation-start chunk — error, abort, empty response. */
export function settlePrefill(): void {
  if (!state.rendered || !glue) return;
  state.rendered = false;
  try { glue.set(ctx, undefined); } catch { /* stale context */ }
}

export function stopPrefillWatch(): void {
  settlePrefill();
  state = freshPrefillState();
  glue = null;
  ctx = null;
}
